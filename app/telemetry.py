"""Structured application events. Call sites supply metadata, never conversation content."""

import json
import logging
import uuid

from langchain_core.callbacks.usage import UsageMetadataCallbackHandler

logger = logging.getLogger("ledger_dary")


def request_id(candidate: str | None) -> str:
    try:
        return uuid.UUID(candidate).hex if candidate else uuid.uuid4().hex
    except ValueError:
        return uuid.uuid4().hex


def event(name: str, **fields):
    logger.info(json.dumps({"event": name, **fields}, separators=(",", ":")))


def record_usage(trace_id: str, usage: UsageMetadataCallbackHandler, tools: list[str] | None = None):
    event(
        "model_usage",
        request_id=trace_id,
        tools=tools,
        models={
            name: {key: counts.get(key, 0) for key in ("input_tokens", "output_tokens", "total_tokens")}
            for name, counts in usage.usage_metadata.items()
        },
    )
