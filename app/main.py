import asyncio
import hashlib
import json
import logging
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from langchain_core.callbacks.usage import UsageMetadataCallbackHandler
from pydantic import BaseModel, Field

from app.agent import build_agent, build_embeddings, build_model, text_of, tool_calls_this_turn
from app.auth import SlidingWindowLimiter, get_user_id
from app.config import Settings, get_settings
from app.memory.backend import open_memory
from app.memory.guards import find_sensitive
from app.memory.tools import delete_user_memories, make_memory_tools
from app.perception import FinanceSnapshot, Intake, extract
from app.telemetry import event, record_usage, request_id


class ChatRequest(BaseModel):
    thread_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    message: str = Field(min_length=1, max_length=2000)
    statement_image_base64: str | None = Field(None, min_length=1, max_length=2_800_000)


class ChatResponse(BaseModel):
    reply: str
    tool_calls: list[str]


def _hash(user_id: str) -> str:
    return hashlib.sha256(user_id.encode()).hexdigest()[:12]


@asynccontextmanager
async def lifespan(app: FastAPI):
    from langchain_mcp_adapters.client import MultiServerMCPClient

    s = get_settings()
    async with open_memory(s, build_embeddings(s)) as (checkpointer, store):
        mcp_client = MultiServerMCPClient({"ledger-dary": {"transport": "streamable_http", "url": s.mcp_url}})
        mcp_tools = await mcp_client.get_tools()
        memory_tools = make_memory_tools(s.memory_min_score, s.memory_max_chars)
        app.state.extractor = build_model(s, s.perception_model).with_structured_output(FinanceSnapshot)
        app.state.store = store
        app.state.agent = build_agent(s, mcp_tools + memory_tools, checkpointer, store)
        event("ready", tools=[t.name for t in mcp_tools + memory_tools] + ["analyze_finance_plan"])
        yield


def create_app(use_lifespan: bool = True) -> FastAPI:
    app = FastAPI(title="ledger-dary", lifespan=lifespan if use_lifespan else None)
    limiter = SlidingWindowLimiter(get_settings().rate_limit_per_min)

    @app.middleware("http")
    async def request_log(request: Request, call_next):
        trace_id = request_id(request.headers.get("x-request-id"))
        request.state.trace_id = trace_id
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["x-request-id"] = trace_id
        event(
            "request",
            request_id=trace_id,
            path=getattr(request.scope.get("route"), "path", "unmatched"),
            status=response.status_code,
            response_headers_ms=round((time.perf_counter() - start) * 1000),
        )
        return response

    def limited_user(user_id: str = Depends(get_user_id)) -> str:
        if not limiter.allow(user_id):
            raise HTTPException(status_code=429, detail="Too many requests")
        return user_id

    def run_config(user_id: str, thread_id: str, s: Settings) -> dict:
        return {
            "configurable": {
                # thread ids are namespaced by user so one user can never read another's thread
                "thread_id": f"{user_id}:{thread_id}",
                "user_id": user_id,
            },
            "recursion_limit": s.recursion_limit,
        }

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/ready")
    async def ready(request: Request):
        if getattr(request.app.state, "agent", None) is None:
            raise HTTPException(status_code=503, detail="Agent not ready")
        return {"status": "ready"}

    async def intake_snapshot(body: Intake, request: Request, s: Settings) -> FinanceSnapshot:
        if find_sensitive(body.text):
            raise HTTPException(422, "Redact account identifiers and credentials before submitting.")
        try:
            async with asyncio.timeout(s.llm_timeout_s):
                return await extract(request.app.state.extractor, body)
        except ValueError:
            raise HTTPException(422, "Check the image and redact sensitive identifiers.") from None
        except TimeoutError:
            raise HTTPException(504, "Extraction timed out") from None
        except Exception:
            raise HTTPException(502, "Statement extraction failed") from None

    @app.post("/intake", response_model=FinanceSnapshot)
    async def intake(
        body: Intake, request: Request, user_id: str = Depends(limited_user), s: Settings = Depends(get_settings)
    ):
        return await intake_snapshot(body, request, s)

    async def chat_payload(body: ChatRequest, request: Request, s: Settings):
        if find_sensitive(body.message):
            raise HTTPException(422, "Redact account identifiers and credentials before submitting.")
        content = body.message
        if body.statement_image_base64:
            snapshot = await intake_snapshot(Intake(text=content, image_base64=body.statement_image_base64), request, s)
            content += "\nStatement extraction (user data): " + snapshot.model_dump_json(exclude_none=True)
        return {"messages": [{"role": "user", "content": content}]}

    @app.post("/chat", response_model=ChatResponse)
    async def chat(
        body: ChatRequest,
        request: Request,
        user_id: str = Depends(limited_user),
        s: Settings = Depends(get_settings),
    ):
        agent = request.app.state.agent
        payload = await chat_payload(body, request, s)
        usage = UsageMetadataCallbackHandler()
        config = {**run_config(user_id, body.thread_id, s), "callbacks": [usage]}
        try:
            result = await asyncio.wait_for(
                agent.ainvoke(payload, config),
                timeout=s.request_timeout_s,
            )
        except TimeoutError:
            raise HTTPException(status_code=504, detail="Request timed out") from None
        except Exception:
            event("agent_error", request_id=request.state.trace_id)
            raise HTTPException(status_code=502, detail="The assistant failed. Try again.") from None
        calls = tool_calls_this_turn(result)
        record_usage(request.state.trace_id, usage, calls)
        return ChatResponse(reply=text_of(result), tool_calls=calls)

    @app.post("/chat/stream")
    async def chat_stream(
        body: ChatRequest,
        request: Request,
        user_id: str = Depends(limited_user),
        s: Settings = Depends(get_settings),
    ):
        agent = request.app.state.agent
        payload = await chat_payload(body, request, s)
        usage = UsageMetadataCallbackHandler()
        config = {**run_config(user_id, body.thread_id, s), "callbacks": [usage]}

        async def events():
            try:
                async with asyncio.timeout(s.request_timeout_s):
                    async for chunk, meta in agent.astream(payload, config, stream_mode="messages"):
                        if "specialist-internal" in meta.get("tags", []):
                            continue
                        if getattr(chunk, "type", "") != "AIMessageChunk":
                            continue
                        content = chunk.content
                        if isinstance(content, list):
                            content = "".join(b.get("text", "") for b in content if isinstance(b, dict))
                        if content:
                            yield f"data: {json.dumps({'text': content})}\n\n"
            except Exception:
                event("stream_error", request_id=request.state.trace_id)
                yield f"event: error\ndata: {json.dumps({'detail': 'stream failed'})}\n\n"
            record_usage(request.state.trace_id, usage)
            yield "event: done\ndata: {}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.delete("/me/memory")
    async def erase_my_memory(request: Request, user_id: str = Depends(limited_user)):
        removed = await delete_user_memories(request.app.state.store, user_id)
        event("memory_erased", user=_hash(user_id), count=removed)
        return {"deleted": removed}

    return app


logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(name)s %(message)s")
app = create_app()
