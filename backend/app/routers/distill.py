from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.finetune import distill, lora
from app.providers import llm
from app.routers.finetune import JobReq

router = APIRouter(prefix="/api/distill", tags=["Distillation & synthetic data"])


def _teachers() -> list[dict]:
    models = [{"id": m.id, "name": m.name, "description": m.description} for m in llm.list_models() if m.provider != "builtin"]
    return models + [{"id": distill.TEMPLATE_TEACHER, "name": "Template generator (no LLM)",
                      "description": "Fills sentence templates; shows the pipeline offline, but the data is repetitive"}]


class GenReq(BaseModel):
    name: str
    teacher: str
    per_category: int = Field(8, ge=2, le=20, description="Tickets to write per category (4 categories)")
    overwrite: bool = Field(False, description="Replace an existing dataset with the same name")
    label_check: bool = Field(False, description="Teacher re-labels each ticket; disagreements are dropped. Off by default: a weak teacher mislabels many good rows")
    evaluate_teacher: bool = Field(True, description="Also score the teacher itself on the real test tickets")

    @field_validator("name")
    @classmethod
    def valid_name(cls, v: str) -> str:
        if not lora.NAME_RE.match(v):
            raise ValueError("Name must be 1-64 letters, digits, '-' or '_'")
        return v


class TrainReq(JobReq):
    examples: None = None
    dataset: str
    epochs: int = Field(4, ge=1, le=10)


@router.get("/info")
def info():
    real = distill.real_tickets()
    return {"teachers": _teachers(), "students": lora.BASE_MODELS, "topics": distill.TOPICS, "personas": distill.PERSONAS,
            "test_tickets": len(real), "test_sample": real[::6]}


@router.post("/generate")
def generate(req: GenReq):
    if req.teacher not in {t["id"] for t in _teachers()}:
        raise HTTPException(400, f"Unknown or unavailable teacher '{req.teacher}'")
    if not req.overwrite and (distill.datasets_dir() / f"{req.name}.json").exists():
        raise HTTPException(409, f"A dataset named '{req.name}' already exists; pick another name or confirm replacing it")
    try:
        job = distill.start_generation(req.name, req.teacher, req.model_dump(exclude={"name", "teacher", "overwrite"}))
    except RuntimeError as e:
        raise HTTPException(409, str(e)) from e
    return job.public()


@router.get("/generate/jobs")
def gen_jobs():
    return {"jobs": [j.public() for j in distill.user_gen_jobs()]}


def _gen_job(job_id: str) -> distill.GenJob:
    job = distill.GEN_JOBS.get(job_id)
    if not job or job.owner != distill.user_scope():
        raise HTTPException(404, "Unknown job")
    return job


@router.get("/generate/jobs/{job_id}")
def gen_job(job_id: str):
    return _gen_job(job_id).public()


@router.post("/generate/jobs/{job_id}/cancel")
def cancel_gen(job_id: str):
    _gen_job(job_id).cancel = True
    return {"ok": True}


@router.get("/datasets")
def datasets():
    return {"datasets": distill.list_datasets()}


def _dataset(name: str) -> dict:
    if not lora.NAME_RE.match(name) or not (distill.datasets_dir() / f"{name}.json").exists():
        raise HTTPException(404, "Unknown dataset")
    return distill.load_dataset(name)


@router.get("/datasets/{name}")
def dataset(name: str):
    return _dataset(name)


@router.delete("/datasets/{name}")
def delete_dataset(name: str):
    _dataset(name)
    (distill.datasets_dir() / f"{name}.json").unlink()
    return {"ok": True}


@router.post("/train")
def train(req: TrainReq):
    """LoRA-train a student only on the synthetic tickets, then test it on the real ones."""
    data = _dataset(req.dataset)
    if len(data["rows"]) < 5:
        raise HTTPException(400, "The dataset needs at least 5 tickets")
    if (lora.adapters_dir() / req.name / "studio_meta.json").exists():
        raise HTTPException(409, f"Adapter '{req.name}' already exists; pick another name or delete it first")
    params = req.model_dump(exclude={"name", "base_model", "examples", "dataset"})
    params |= {"method": "distill", "dataset": req.dataset, "teacher": data["teacher"]}
    try:
        job = lora.start_job(req.name, req.base_model, distill.as_examples(data["rows"]), params,
                             evals=distill.as_examples(distill.real_tickets()))
    except RuntimeError as e:
        raise HTTPException(409, str(e)) from e
    return job.public()
