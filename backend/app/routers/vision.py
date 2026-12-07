from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel, Field

from app.config import get_settings
from app.multimodal import vision

router = APIRouter(prefix="/api/vision", tags=["Multimodal"])
MAX_UPLOAD = 10 * 1024 * 1024
Provider = Literal["local", "openai"]


def _image(file: UploadFile) -> Image.Image:
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Image must be 10 MB or smaller")
    try:
        return vision.open_image(data)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


def _check_provider(provider: str) -> None:
    if provider not in ("local", "openai"):
        raise HTTPException(422, "provider must be local or openai")
    if provider == "openai" and not get_settings().openai_api_key:
        raise HTTPException(400, "Set OPENAI_API_KEY to use OpenAI")


class SearchReq(BaseModel):
    query: str = Field(..., min_length=1, max_length=300)
    k: int = Field(6, ge=1, le=24)


class GenerateReq(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=500)
    negative_prompt: str | None = Field(None, max_length=300)
    provider: Provider = "local"
    steps: int = Field(20, ge=1, le=50)
    size: Literal[256, 384, 512] = 384
    seed: int | None = Field(None, ge=0, lt=2**31)
    save: bool = True


@router.get("/status")
def status():
    return {"images": vision.get_gallery().col.count(), "openai": bool(get_settings().openai_api_key),
            "models": {"embedding": vision.CLIP_MODEL, "caption": vision.CAPTION_MODEL,
                       "generation": vision.DIFFUSION_MODEL, "openai_generation": vision.OPENAI_IMAGE_MODEL}}


@router.get("/images")
def list_images():
    return {"images": vision.get_gallery().items()}


@router.get("/images/{image_id}/file")
def image_file(image_id: str):
    p = vision.get_gallery().path(image_id)
    if not p:
        raise HTTPException(404, "Image not found")
    return FileResponse(p, media_type="image/jpeg")


@router.delete("/images/{image_id}")
def delete_image(image_id: str):
    if not vision.get_gallery().delete(image_id):
        raise HTTPException(404, "Image not found")
    return {"deleted": image_id}


@router.post("/images")
def upload_image(file: UploadFile = File(...), provider: str = Form("local")):
    _check_provider(provider)
    return vision.get_gallery().add(_image(file), file.filename or "upload.jpg", provider=provider)


@router.post("/samples")
def load_samples():
    added = vision.get_gallery().load_samples()
    return {"added": len(added), "total": vision.get_gallery().col.count()}


@router.post("/search")
def search_text(req: SearchReq):
    return {"query": req.query, "results": vision.get_gallery().search(vision.embed_texts([req.query])[0], req.k)}


@router.post("/search/image")
def search_image(file: UploadFile = File(...), k: int = Form(6)):
    k = max(1, min(k, 24))
    return {"results": vision.get_gallery().search(vision.embed_images([_image(file)])[0], k)}


@router.post("/caption")
def caption_image(file: UploadFile = File(...), provider: str = Form("local")):
    _check_provider(provider)
    return vision.caption(_image(file), provider)


@router.post("/classify")
def classify_image(file: UploadFile = File(...), labels: str = Form(...)):
    names = list(dict.fromkeys(label.strip() for label in labels.split(",") if label.strip()))
    if not 2 <= len(names) <= 20:
        raise HTTPException(400, "Give between 2 and 20 comma-separated labels")
    return {"scores": vision.zero_shot(_image(file), names)}


@router.post("/generate")
def generate_image(req: GenerateReq):
    _check_provider(req.provider)
    out = vision.generate(req.prompt, req.provider, req.steps, req.size, req.seed, req.negative_prompt)
    img = out.pop("image")
    saved = None
    if req.save and not out["nsfw_filtered"]:
        saved = vision.get_gallery().add(img, "generated", caption_text=req.prompt, prompt=req.prompt,
                                         model=out["model"])
    return {**out, "b64": vision.to_b64(img), "saved": saved}
