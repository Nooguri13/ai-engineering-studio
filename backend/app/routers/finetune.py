import shutil

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.finetune import dpo, lora

router = APIRouter(prefix="/api/finetune", tags=["Fine-tuning (LoRA)"])


class Example(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    completion: str = Field(min_length=1, max_length=2000)


class JobReq(BaseModel):
    name: str
    base_model: str = "HuggingFaceTB/SmolLM2-135M-Instruct"
    examples: list[Example] | None = Field(None, description="Custom data; omit to use the support-ticket sample")
    rank: int = Field(8, ge=1, le=64)
    alpha: int = Field(16, ge=1, le=128)
    learning_rate: float = Field(1e-3, gt=0, le=1e-2)
    epochs: int = Field(3, ge=1, le=10)
    batch_size: int = Field(8, ge=1, le=16)
    max_len: int = Field(128, ge=32, le=512)

    @field_validator("name")
    @classmethod
    def valid_name(cls, v: str) -> str:
        if not lora.NAME_RE.match(v):
            raise ValueError("Name must be 1-64 letters, digits, '-' or '_'")
        return v

    @field_validator("base_model")
    @classmethod
    def known_model(cls, v: str) -> str:
        if v not in lora.BASE_MODELS:
            raise ValueError(f"Base model must be one of {list(lora.BASE_MODELS)}")
        return v

    @field_validator("examples")
    @classmethod
    def enough_examples(cls, v):
        if v is not None and not 5 <= len(v) <= 1000:
            raise ValueError("Provide between 5 and 1000 examples")
        return v


class Pair(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    chosen: str = Field(min_length=1, max_length=2000)
    rejected: str = Field(min_length=1, max_length=2000)


class PreferenceJobReq(JobReq):
    examples: None = None
    pairs: list[Pair] | None = Field(None, description="Custom preference pairs; omit to use the concise-answers sample")
    loss: str = Field("dpo", pattern="^(dpo|ipo|hinge)$")
    beta: float = Field(0.1, gt=0, le=5)
    learning_rate: float = Field(5e-4, gt=0, le=1e-2)
    epochs: int = Field(3, ge=1, le=10)
    batch_size: int = Field(4, ge=1, le=8)
    max_len: int = Field(160, ge=32, le=256)

    @field_validator("pairs")
    @classmethod
    def enough_pairs(cls, v):
        if v is not None and not 5 <= len(v) <= 1000:
            raise ValueError("Provide between 5 and 1000 pairs")
        if v is not None and len({p.prompt for p in v}) < 2:
            raise ValueError("Use at least 2 different prompts, so one can be held out for evaluation")
        return v


class CompareReq(BaseModel):
    adapter: str
    prompt: str
    max_new_tokens: int = Field(48, ge=1, le=256)


@router.get("/base-models")
def base_models():
    return {"models": [{"id": k, "description": v} for k, v in lora.BASE_MODELS.items()], "lora_targets": lora.LORA_TARGETS}


@router.get("/sample-dataset")
def sample_dataset():
    return {"instruction": lora.TICKET_INSTRUCTION, "examples": lora.ticket_dataset()}


@router.post("/jobs")
def create_job(req: JobReq):
    _check_free(req.name)
    examples = [e.model_dump() for e in req.examples] if req.examples else lora.ticket_dataset()
    params = req.model_dump(exclude={"name", "base_model", "examples"})
    try:
        job = lora.start_job(req.name, req.base_model, examples, params)
    except RuntimeError as e:
        raise HTTPException(409, str(e)) from e
    return job.public()


@router.get("/preference/sample-dataset")
def preference_sample():
    return {**dpo.sample_pairs(), "losses": dpo.LOSSES}


@router.post("/preference/jobs")
def create_preference_job(req: PreferenceJobReq):
    _check_free(req.name)
    pairs = [x.model_dump() for x in req.pairs] if req.pairs else dpo.sample_pairs()["pairs"]
    params = req.model_dump(exclude={"name", "base_model", "examples", "pairs"})
    try:
        job = dpo.start_job(req.name, req.base_model, pairs, params)
    except RuntimeError as e:
        raise HTTPException(409, str(e)) from e
    return job.public()


def _check_free(name: str) -> None:
    if (lora.adapters_dir() / name / "studio_meta.json").exists():
        raise HTTPException(409, f"Adapter '{name}' already exists; pick another name or delete it first")


@router.get("/jobs")
def list_jobs():
    return {"jobs": [j.public() for j in lora.user_jobs()]}


def _job(job_id: str) -> lora.Job:
    job = next((j for j in lora.user_jobs() if j.id == job_id), None)
    if job is None:
        raise HTTPException(404, "Job not found")
    return job


@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    return _job(job_id).public()


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    _job(job_id).cancel = True
    return {"ok": True}


@router.get("/adapters")
def adapters():
    return {"adapters": lora.list_adapters()}


def _adapter_path(name: str):
    if not lora.NAME_RE.match(name) or not (lora.adapters_dir() / name / "studio_meta.json").exists():
        raise HTTPException(404, "Adapter not found")
    return lora.adapters_dir() / name


@router.delete("/adapters/{name}")
def delete_adapter(name: str):
    shutil.rmtree(_adapter_path(name))
    lora._load_adapter.cache_clear()
    return {"ok": True}


@router.post("/compare")
def compare(req: CompareReq):
    _adapter_path(req.adapter)
    return lora.compare(req.adapter, req.prompt, req.max_new_tokens)
