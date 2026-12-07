from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from app.docai import service

router = APIRouter(prefix="/api/docai", tags=["Document AI"])
OcrMode = Literal["auto", "always", "never"]


async def _analyze(name: str, data: bytes, ocr: str) -> dict:
    try:
        return await run_in_threadpool(service.analyze, name, data, ocr)
    except service.Busy as e:
        raise HTTPException(503, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except Exception as e:
        raise HTTPException(400, f"Could not read this file as a PDF or image ({type(e).__name__})") from e


@router.get("/samples")
def samples():
    return {"samples": service.samples()}


@router.post("/samples/{name}")
async def analyze_sample(name: str, ocr: OcrMode = "auto"):
    if name not in {s["name"] for s in service.samples()}:
        raise HTTPException(404, "Unknown sample")
    return await _analyze(name, (service.SAMPLES / name).read_bytes(), ocr)


@router.post("/analyze")
async def analyze(file: UploadFile = File(...), ocr: OcrMode = Form("auto")):
    data = await file.read(service.MAX_BYTES + 1)
    return await _analyze(file.filename or "document", data, ocr)


@router.get("/docs")
def docs():
    return {"docs": service.list_docs()}


def _load(doc_id: str) -> dict:
    try:
        return service.load(doc_id)
    except FileNotFoundError as e:
        raise HTTPException(404, "Unknown document") from e


@router.get("/docs/{doc_id}")
def doc(doc_id: str):
    return _load(doc_id)


@router.get("/docs/{doc_id}/pages/{n}.png")
def page_image(doc_id: str, n: int):
    _load(doc_id)
    path = service.doc_path(doc_id) / f"page-{n}.png"
    if not path.exists():
        raise HTTPException(404, "Unknown page")
    return FileResponse(path, media_type="image/png")


@router.delete("/docs/{doc_id}")
def delete(doc_id: str):
    _load(doc_id)
    service.delete(doc_id)
    return {"ok": True}


@router.post("/docs/{doc_id}/kb")
async def add_to_kb(doc_id: str):
    _load(doc_id)
    try:
        return await run_in_threadpool(service.add_to_kb, doc_id)
    except FileExistsError as e:
        raise HTTPException(409, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/benchmark")
async def benchmark():
    if not service._SLOTS.acquire(timeout=60):
        raise HTTPException(503, "The document analyser is busy; try again in a minute")
    try:
        return await run_in_threadpool(service.benchmark)
    finally:
        service._SLOTS.release()
