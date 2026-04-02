# ruff: noqa: T201

import os
from collections.abc import Awaitable, Callable

import sentry_sdk
from fastapi import Body
import uvicorn
from dotenv import load_dotenv
from fastapi import APIRouter, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from neuronpedia_autointerp_client.models.explain_default_post_request import (
    ExplainDefaultPostRequest,
)
from neuronpedia_autointerp_client.models.score_embedding_post_request import (
    ScoreEmbeddingPostRequest,
)
from neuronpedia_autointerp_client.models.score_fuzz_detection_post_request import (
    ScoreFuzzDetectionPostRequest,
)

from neuronpedia_autointerp.local_mlx import LOCAL_AUTOINTERP_RUNTIME
from neuronpedia_autointerp.routes.explain.default import explain_default
from neuronpedia_autointerp.routes.score.embedding import generate_score_embedding
from neuronpedia_autointerp.routes.score.fuzz_detection import (
    generate_score_fuzz_detection,
)

VERSION_PREFIX_PATH = "/v1"

router = APIRouter(prefix=VERSION_PREFIX_PATH)

# Load environment variables from .env file
load_dotenv()
SECRET = os.getenv("SECRET")

# only initialize sentry if we have a dsn
if os.getenv("SENTRY_DSN"):
    print("initializing sentry")
    sentry_sdk.init(
        dsn=os.getenv("SENTRY_DSN"),
        # Set traces_sample_rate to 1.0 to capture 100%
        # of transactions for tracing.
        traces_sample_rate=1.0,
        _experiments={
            # Set continuous_profiling_auto_start to True
            # to automatically start the profiler on when
            # possible.
            "continuous_profiling_auto_start": True,
        },
    )

class LocalChatMessage(BaseModel):
    role: str
    content: str


class LocalChatCompletionRequest(BaseModel):
    model: str
    system: str | None = None
    messages: list[LocalChatMessage]
    maxTokens: int = 160
    temperature: float = 0.0
    responseFormat: str | None = None


class LocalEmbedTextRequest(BaseModel):
    texts: list[str]
    dimensions: int = 256


@router.post("/explain/default")
async def explanation_endpoint(
    request: ExplainDefaultPostRequest = Body(
        ...,
        example={
            "activations": [
                {
                    "tokens": ["The", "cat", "sat", "on", "the", "mat"],
                    "values": [0.0, 0.8, 0.0, 0.0, 0.0, 0.0],
                },
                {"tokens": ["I", " like", " felines"], "values": [0, 0, 0.9]},
            ],
            "openrouter_key": "YOUR_OPENROUTER_KEY",
            "model": "openai/gpt-4o-mini",
        },
    ),
):
    print("Explain Default Called")
    return await explain_default(request)


@router.post("/score/embedding")
async def score_embedding_endpoint(request: ScoreEmbeddingPostRequest):
    print("Score Embedding Called")
    return await generate_score_embedding(request)


@router.post("/score/fuzz-detection")
async def score_fuzz_detection_endpoint(request: ScoreFuzzDetectionPostRequest):
    print("Score Fuzz Detection Called")
    return await generate_score_fuzz_detection(request)


@router.post("/internal/chat-completion")
async def local_chat_completion_endpoint(request: LocalChatCompletionRequest):
    if not LOCAL_AUTOINTERP_RUNTIME.supports_local_model(request.model):
        raise HTTPException(status_code=400, detail="Unsupported local model")
    content = LOCAL_AUTOINTERP_RUNTIME.complete(
        model_name=request.model,
        system=request.system,
        messages=[message.model_dump() for message in request.messages],
        max_tokens=request.maxTokens,
        temperature=request.temperature,
        response_format=request.responseFormat,
    )
    return {"content": content}


@router.post("/internal/embed-text")
async def local_embed_text_endpoint(request: LocalEmbedTextRequest):
    embeddings = LOCAL_AUTOINTERP_RUNTIME.embed_texts(request.texts)
    sliced_embeddings = [embedding[: request.dimensions] for embedding in embeddings]
    return {"embeddings": sliced_embeddings}


app = FastAPI()
app.include_router(router)


@app.on_event("startup")  # type: ignore[deprecated]
async def startup_event():
    return None


@app.middleware("http")
async def check_secret_key(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    # if we didn't specify a secret, then just allow the request through
    if SECRET is None:
        return await call_next(request)
    secret_key = request.headers.get("X-SECRET-KEY")
    if not secret_key or secret_key != SECRET:
        return JSONResponse(
            status_code=401,
            content={
                "error": "Invalid secret in X-SECRET-KEY header. Check that it matches the SECRET set in the server .env file."
            },
        )
    response = await call_next(request)
    return response  # noqa: RET504


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5003)
