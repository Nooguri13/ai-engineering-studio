import concurrent.futures as cf
import contextvars

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.providers.llm import chat, list_models
from app.rag.prompts import STRATEGIES, build_strategy_messages

router = APIRouter(prefix="/api/llm", tags=["LLMs & Prompts"])


class ChatReq(BaseModel):
    messages: list[dict]
    model: str | None = None
    temperature: float = 0.3
    max_tokens: int = 512


class CompareReq(BaseModel):
    prompt: str
    models: list[str] = Field(min_length=1, max_length=10)
    system: str = "You are a helpful assistant. Be concise."
    temperature: float = 0.3
    max_tokens: int = 256


class PromptReq(BaseModel):
    strategy: str
    input: str
    model: str | None = None
    system: str | None = None
    temperature: float = 0.3


@router.get("/models")
def models():
    return {"models": [m.__dict__ for m in list_models()]}


@router.post("/chat")
def chat_once(req: ChatReq):
    try:
        return chat(req.messages, req.model, req.temperature, req.max_tokens).dict()
    except ValueError as e:  # unknown or disabled model
        raise HTTPException(400, str(e)) from e


@router.post("/compare")
def compare(req: CompareReq):
    """Run the same prompt across multiple models in parallel and compare quality, latency and cost."""
    msgs = [{"role": "system", "content": req.system}, {"role": "user", "content": req.prompt}]

    def one(m):
        try:
            return chat(msgs, m, req.temperature, req.max_tokens, feature="model-arena").dict()
        except Exception as e:  # noqa: BLE001
            return {"model": m, "error": str(e)}

    with cf.ThreadPoolExecutor(max_workers=len(req.models)) as ex:
        # copy_context: workers must see the signed-in user (data scope and quota)
        ctxs = [contextvars.copy_context() for _ in req.models]  # one per worker; a Context can't be shared
        return {"results": list(ex.map(lambda c, m: c.run(one, m), ctxs, req.models))}


@router.get("/prompt-strategies")
def strategies():
    return {"strategies": [{"id": k, "description": v["description"], "system": v["system"],
                            "template": v["template"]} for k, v in STRATEGIES.items()]}


@router.post("/prompt")
def run_prompt(req: PromptReq):
    if req.strategy not in STRATEGIES:
        raise HTTPException(400, "unknown strategy")
    msgs = build_strategy_messages(req.strategy, req.input, req.system)
    res = chat(msgs, req.model, req.temperature, feature="prompt-lab").dict()
    return {**res, "rendered_messages": msgs}
