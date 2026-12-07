"""Multimodal AI: CLIP image/text embeddings, image search, captioning, zero-shot labels and text-to-image."""
import base64
import hashlib
import io
import json
import random
import re
import threading
import time
import uuid
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from app.config import get_settings
from app.core.auth import metered, user_data_dir, user_scope
from app.core.costs import IMAGE_PRICING, IMAGE_PROMPT_PRICE_PER_TOKEN, estimate_cost
from app.core.storage import log_usage

CLIP_MODEL = "openai/clip-vit-base-patch32"
CAPTION_MODEL = "Salesforce/blip-image-captioning-base"
DIFFUSION_MODEL = "nota-ai/bk-sdm-tiny"
OPENAI_IMAGE_MODEL = "gpt-image-1-mini"
SAMPLES = Path(__file__).resolve().parents[2] / "sample_data" / "images"
MAX_PIXELS = 40_000_000
_ID = re.compile(r"^[0-9a-f]{32}$")

_models: dict = {}
_load_lock = threading.Lock()
_gen_lock = threading.Lock()


def _load(name: str):
    with _load_lock:
        if name not in _models:
            import torch

            if name == "clip":
                from transformers import CLIPModel, CLIPProcessor

                _models[name] = CLIPModel.from_pretrained(CLIP_MODEL).eval(), CLIPProcessor.from_pretrained(CLIP_MODEL)
            elif name == "blip":
                from transformers import BlipForConditionalGeneration, BlipProcessor

                _models[name] = (BlipForConditionalGeneration.from_pretrained(CAPTION_MODEL).eval(),
                                 BlipProcessor.from_pretrained(CAPTION_MODEL))
            else:
                from diffusers import StableDiffusionPipeline

                _models[name] = StableDiffusionPipeline.from_pretrained(DIFFUSION_MODEL, dtype=torch.float32,
                                                                        use_safetensors=True)
    return _models[name]


def open_image(data: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(data))
        if img.width * img.height > MAX_PIXELS:
            raise ValueError("Image is too large")
        img.load()  # decode pixels first so corrupt data is rejected, not hidden by the EXIF fallback
        try:
            img = ImageOps.exif_transpose(img)
        except Exception:  # noqa: BLE001 - a damaged EXIF block should not reject decodable pixels
            pass
        return img.convert("RGB")
    except (OSError, Image.DecompressionBombError) as e:
        raise ValueError("Not a valid image file") from e


def to_b64(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, fmt)
    return base64.b64encode(buf.getvalue()).decode()


def _unit(t) -> np.ndarray:
    t = getattr(t, "pooler_output", t)  # transformers 5 returns a model output, older versions a tensor
    return (t / t.norm(dim=-1, keepdim=True)).numpy()


def embed_images(imgs: list[Image.Image]) -> np.ndarray:
    """CLIP maps images and text into the same 512-d space, so a text query can find an image."""
    import torch

    model, proc = _load("clip")
    with torch.no_grad():
        return _unit(model.get_image_features(**proc(images=imgs, return_tensors="pt")))


def embed_texts(texts: list[str]) -> np.ndarray:
    import torch

    model, proc = _load("clip")
    with torch.no_grad():
        return _unit(model.get_text_features(**proc(text=texts, return_tensors="pt", padding=True, truncation=True)))


def zero_shot(img: Image.Image, labels: list[str]) -> list[dict]:
    """CLIP zero-shot: softmax over image-text similarity for prompts like 'a photo of a dog'."""
    model, _ = _load("clip")
    sims = embed_texts([f"a photo of a {label}" for label in labels]) @ embed_images([img])[0]
    logits = model.logit_scale.exp().item() * sims
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    return sorted(({"label": label, "score": round(float(p), 4), "similarity": round(float(s), 4)}
                   for label, p, s in zip(labels, probs, sims)), key=lambda r: -r["score"])


@metered
def caption(img: Image.Image, provider: str = "local") -> dict:
    s = get_settings()
    start = time.perf_counter()
    in_tok = out_tok = 0
    cost = 0.0
    if provider == "openai":
        if not s.openai_api_key:
            raise ValueError("Set OPENAI_API_KEY to caption with OpenAI")
        from openai import OpenAI

        url = "data:image/jpeg;base64," + to_b64(img, "JPEG")
        resp = OpenAI(api_key=s.openai_api_key).chat.completions.create(
            model=s.openai_chat_model, max_tokens=60,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": "Describe this image in one short sentence."},
                {"type": "image_url", "image_url": {"url": url, "detail": "low"}}]}])
        text, model = (resp.choices[0].message.content or "").strip(), s.openai_chat_model
        in_tok, out_tok = resp.usage.prompt_tokens, resp.usage.completion_tokens
        cost = estimate_cost(model, in_tok, out_tok).cost_usd
    else:
        import torch

        blip, proc = _load("blip")
        with torch.no_grad():
            out = blip.generate(**proc(images=img, return_tensors="pt"), max_new_tokens=30)
        text, model, provider = proc.decode(out[0], skip_special_tokens=True).strip(), CAPTION_MODEL, "huggingface"
    latency = (time.perf_counter() - start) * 1000
    log_usage("image-captioning", model, provider, in_tok, out_tok, round(cost, 6), latency)
    return {"caption": text, "model": model, "provider": provider, "latency_ms": round(latency), "cost_usd": cost}


@metered
def generate(prompt: str, provider: str = "local", steps: int = 20, size: int = 384, seed: int | None = None,
             negative_prompt: str | None = None) -> dict:
    s = get_settings()
    start = time.perf_counter()
    nsfw = False
    if provider == "openai":
        if not s.openai_api_key:
            raise ValueError("Set OPENAI_API_KEY to generate with OpenAI")
        from openai import OpenAI

        resp = OpenAI(api_key=s.openai_api_key).images.generate(model=OPENAI_IMAGE_MODEL, prompt=prompt,
                                                                size="1024x1024", quality="low")
        img = open_image(base64.b64decode(resp.data[0].b64_json))
        prompt_tokens = getattr(resp.usage, "input_tokens", 0) or 0
        cost = IMAGE_PRICING[OPENAI_IMAGE_MODEL] + prompt_tokens * IMAGE_PROMPT_PRICE_PER_TOKEN
        model, steps, size = OPENAI_IMAGE_MODEL, 0, 1024
    else:
        import torch

        pipe = _load("diffusion")
        seed = random.randrange(2**31) if seed is None else seed
        with _gen_lock:  # one diffusion run at a time; parallel runs just thrash the CPU
            out = pipe(prompt, negative_prompt=negative_prompt or None, num_inference_steps=steps, height=size,
                       width=size, generator=torch.Generator().manual_seed(seed))
        img, model, cost, provider = out.images[0], DIFFUSION_MODEL, 0.0, "huggingface"
        nsfw = bool(out.nsfw_content_detected and out.nsfw_content_detected[0])
    latency = (time.perf_counter() - start) * 1000
    log_usage("image-generation", model, provider, 0, 0, cost, latency, images=1)
    return {"image": img, "model": model, "provider": provider, "latency_ms": round(latency), "cost_usd": cost,
            "seed": seed, "steps": steps, "size": size, "nsfw_filtered": nsfw}


class Gallery:
    """Image files on disk + CLIP vectors in a Chroma collection (cosine distance)."""

    def __init__(self, uid: str | None = None):
        import chromadb

        s = get_settings()
        self.dir = user_data_dir() / "images"
        self.dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(s.data_dir / "chroma"))
        name = f"images_clip_b32_{hashlib.sha256(uid.encode()).hexdigest()[:24]}" if uid else "images_clip_b32"
        self.col = client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})

    def add(self, img: Image.Image, source: str, caption_text: str | None = None, provider: str = "local",
            **extra) -> dict:
        img = img.copy()
        img.thumbnail((768, 768))
        cap = caption_text or caption(img, provider)["caption"]
        image_id = uuid.uuid4().hex
        img.save(self.dir / f"{image_id}.jpg", "JPEG", quality=88)
        meta = {"source": source, "caption": cap, "created": time.time(), "width": img.width, "height": img.height,
                **extra}
        self.col.add(ids=[image_id], embeddings=[embed_images([img])[0].tolist()], metadatas=[meta], documents=[cap])
        return {"id": image_id, **meta}

    def items(self) -> list[dict]:
        got = self.col.get(include=["metadatas"])
        return sorted(({"id": i, **m} for i, m in zip(got["ids"], got["metadatas"])), key=lambda r: -r["created"])

    def search(self, vec: np.ndarray, k: int) -> list[dict]:
        if self.col.count() == 0:
            return []
        res = self.col.query(query_embeddings=[vec.tolist()], n_results=min(k, self.col.count()))
        return [{"id": i, **m, "score": round(1 - d, 4)}
                for i, m, d in zip(res["ids"][0], res["metadatas"][0], res["distances"][0])]

    def path(self, image_id: str) -> Path | None:
        p = self.dir / f"{image_id}.jpg"
        return p if _ID.match(image_id) and p.exists() else None

    def delete(self, image_id: str) -> bool:
        p = self.path(image_id)
        if not p:
            return False
        self.col.delete(ids=[image_id])
        p.unlink(missing_ok=True)
        return True

    def load_samples(self) -> list[dict]:
        prompts = json.loads((SAMPLES / "prompts.json").read_text())
        have = {m["source"] for m in self.col.get(include=["metadatas"])["metadatas"]}
        return [self.add(Image.open(SAMPLES / f"{name}.jpg").convert("RGB"), f"{name}.jpg", prompt=prompt)
                for name, prompt in prompts.items() if f"{name}.jpg" not in have]


@lru_cache
def _gallery(uid: str | None) -> Gallery:
    return Gallery(uid)


def get_gallery() -> Gallery:
    """The signed-in user's gallery (or the shared one when auth is off)."""
    return _gallery(user_scope())
