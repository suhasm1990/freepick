"""OpenAI-compatible endpoint so any agent framework can use picked chains.

    modelpick serve modelpick-out/*/picked.yaml --port 4141

Then point the OpenAI SDK, LangChain, LangGraph, Cline, etc. at
http://127.0.0.1:4141/v1 with model="<task name>" (e.g. "ev-charging").
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from .client import ModelPick, NoModelAvailable


def build_app(picked_files: list[str | Path], config: dict[str, Any] | None = None, transport=None):
    try:
        from starlette.applications import Starlette
        from starlette.requests import Request
        from starlette.responses import JSONResponse, StreamingResponse
        from starlette.routing import Route
    except ImportError as e:
        raise SystemExit("serve needs: uv tool install 'modelpick[agents]'") from e

    pickers: dict[str, ModelPick] = {}
    for f in picked_files:
        fp = ModelPick.load(f, config=config, transport=transport)
        pickers[fp.picked["task"]] = fp

    async def models(_req: Request):
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {"id": name, "object": "model", "owned_by": "modelpick", "chain": fp.chain}
                    for name, fp in pickers.items()
                ],
            }
        )

    async def chat(req: Request):
        body = await req.json()
        name = body.get("model")
        fp = pickers.get(name) or (next(iter(pickers.values())) if name in (None, "auto") and pickers else None)
        if fp is None:
            return JSONResponse(
                {"error": {"message": f"unknown model {name!r}; have {list(pickers)}"}}, status_code=404
            )
        params = {k: body[k] for k in ("temperature", "max_tokens", "top_p", "stop", "response_format") if k in body}
        try:
            text = await fp.achat(body.get("messages", []), **params)
        except NoModelAvailable as e:
            return JSONResponse({"error": {"message": str(e)}}, status_code=503)
        cid, created = f"chatcmpl-{uuid.uuid4().hex[:12]}", int(time.time())
        served = fp.last_ref or name
        if body.get("stream"):

            async def sse():
                chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": served,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk)}\n\n"
                end = {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                yield f"data: {json.dumps(end)}\n\ndata: [DONE]\n\n"

            return StreamingResponse(sse(), media_type="text/event-stream")
        return JSONResponse(
            {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": served,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {},
            }
        )

    return Starlette(
        routes=[
            Route("/v1/models", models, methods=["GET"]),
            Route("/v1/chat/completions", chat, methods=["POST"]),
        ]
    )


def main(picked_files: list[str], host: str = "127.0.0.1", port: int = 4141) -> None:
    import uvicorn

    uvicorn.run(build_app(picked_files), host=host, port=port, log_level="info")
