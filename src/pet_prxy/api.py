import json
import logging
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from pet_prxy.config import Config
from pet_prxy.masking import Masker, Unmasker
from pet_prxy.ner import NERPipeline, PrivacyFilterModel, RegexDetector
from pet_prxy.storage import SQLiteRepository
from pet_prxy.upstream import UpstreamClient

logger = logging.getLogger(__name__)


def extract_or_create_session_id(headers: Any, header_name: str) -> str:
    """Извлекает session_id из заголовков или генерирует новый UUID."""
    session_id = headers.get(header_name)
    if session_id and session_id.strip():
        return session_id.strip()
    return str(uuid.uuid4())


def resolve_auth_header(request: Request, config: Config) -> str | None:
    if config.upstream_api_key is not None:
        return f"Bearer {config.upstream_api_key}"
    return request.headers.get("Authorization")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    config = Config.from_env()
    logging.basicConfig(level=config.log_level)

    repo = SQLiteRepository(config.sqlite_db_path)
    await repo.init_db()
    logger.info("Database initiated")

    regex_detector = RegexDetector()
    ml_model = PrivacyFilterModel(config.model_path)
    ml_model.load_model()
    logger.info("Model loaded")
    
    ner_pipeline = NERPipeline(regex_detector=regex_detector, ml_model=ml_model)

    app.state.config = config
    app.state.repo = repo
    app.state.masker = Masker(ner=ner_pipeline, repo=repo)
    app.state.unmasker = Unmasker(repo=repo)
    app.state.upstream = UpstreamClient(base_url=config.upstream_base_url)

    logger.info("LLM NER-Masking Proxy started")
    try:
        yield
    finally:
        await app.state.upstream.close()
        logger.info("LLM NER-Masking Proxy stopped")


app = FastAPI(title="LLM NER-Masking Proxy", lifespan=lifespan)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    config: Config = request.app.state.config
    repo: SQLiteRepository = request.app.state.repo
    masker: Masker = request.app.state.masker
    unmasker: Unmasker = request.app.state.unmasker
    upstream: UpstreamClient = request.app.state.upstream

    try:
        raw_payload: dict[str, Any] = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON payload") from exc

    messages = raw_payload.get("messages")
    if not isinstance(messages, list):
        raise HTTPException(status_code=400, detail="Field 'messages' must be a list")

    session_id = extract_or_create_session_id(request.headers, config.session_header)
    auth_header = resolve_auth_header(request, config)
    model_name = raw_payload.get("model", "unknown")
    is_stream = bool(raw_payload.get("stream", False))

    # Маскирование входящих сообщений
    masked_messages, _ = await masker.mask_messages(session_id, messages)
    masked_payload = {**raw_payload, "messages": masked_messages}

    response_headers = {config.session_header: session_id}

    # --- Обычный (не потоковый) запрос ---
    if not is_stream:
        upstream_resp = await upstream.send_request(masked_payload, auth_header)

        if upstream_resp.is_error:
            # if config.enable_audit_log:
            #     pass
            return Response(
                content=upstream_resp.content,
                status_code=upstream_resp.status_code,
                media_type=upstream_resp.headers.get("content-type", "application/json"),
                headers=response_headers,
            )

        masked_response = upstream_resp.json()
        unmasked_response = await unmasker.unmask_response(session_id, masked_response)

        if config.enable_audit_log:
            await repo.save_audit_log(
                session_id=session_id,
                model=model_name,
                raw_req=json.dumps(raw_payload, ensure_ascii=False),
                masked_req=json.dumps(masked_payload, ensure_ascii=False),
                masked_res=json.dumps(masked_response, ensure_ascii=False),
                unmasked_res=json.dumps(unmasked_response, ensure_ascii=False),
                is_stream=False,
            )

        return JSONResponse(content=unmasked_response, headers=response_headers)

    upstream_resp = await upstream.open_stream(masked_payload, auth_header)

    if upstream_resp.status_code != 200:
        error_body = await upstream_resp.aread()
        await upstream_resp.aclose()
        return Response(
            content=error_body,
            status_code=upstream_resp.status_code,
            media_type=upstream_resp.headers.get("content-type", "application/json"),
            headers=response_headers,
        )

    async def event_stream() -> AsyncGenerator[str, None]:
        masked_chunks: list[str] = []
        unmasked_chunks: list[str] = []

        async def capture_masked_stream() -> AsyncGenerator[str, None]:
            async for chunk in upstream_resp.aiter_text():
                masked_chunks.append(chunk)
                yield chunk

        try:
            async for unmasked_chunk in unmasker.unmask_stream(
                session_id, capture_masked_stream()
            ):
                unmasked_chunks.append(unmasked_chunk)
                yield unmasked_chunk
        finally:
            await upstream_resp.aclose()

        if config.enable_audit_log:
            await repo.save_audit_log(
                session_id=session_id,
                model=model_name,
                raw_req=json.dumps(raw_payload, ensure_ascii=False),
                masked_req=json.dumps(masked_payload, ensure_ascii=False),
                masked_res="".join(masked_chunks),
                unmasked_res="".join(unmasked_chunks),
                is_stream=True,
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers=response_headers,
    )


@app.get("/v1/models")
async def list_models(request: Request) -> Response:
    upstream: UpstreamClient = request.app.state.upstream
    auth_header = request.headers.get("authorization")

    upstream_resp = await upstream.list_models(auth_header)

    return Response(
        content=upstream_resp.content,
        status_code=upstream_resp.status_code,
        media_type=upstream_resp.headers.get("content-type", "application/json"),
    )