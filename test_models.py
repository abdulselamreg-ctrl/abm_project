#!/usr/bin/env python
"""Utility to sanity‑check LLM model endpoints.

This script asynchronously pings a list of models and reports whether each
model appears to be operational.  It demonstrates good practices such as:

* type‑hinted functions and a small data model for results
* an ``Enum`` for status codes instead of magic strings
* centralised error‑to‑status mapping
* concurrent execution via ``asyncio.gather``
* the standard ``logging`` module instead of ``print`` statements

The original version performed the same checks but suffered from a number of
issues (hard‑coded ``sys.path`` manipulation, duplicated error handling, dead
code, sequential model testing, etc.).  Those problems have been addressed in
the refactored implementation below.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from dataclasses import dataclass
from enum import Enum
from typing import List

# ---------------------------------------------------------------------------
# Adjust module search path – prefer installing the package in editable mode.
# ---------------------------------------------------------------------------
sys.path.append("services")  # TODO: replace with proper package installation.

from services.llm import llm_service

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)


# ---------------------------------------------------------------------------
# Status Enum & Result dataclass
# ---------------------------------------------------------------------------
class ModelStatus(str, Enum):
    """Enum representing possible model health states."""

    WORKING = "WORKING"
    NOT_FOUND = "NOT_FOUND"
    AUTH_ERROR = "AUTH_ERROR"
    RATE_LIMITED = "RATE_LIMITED"
    SLOW_UNRESPONSIVE = "SLOW/UNRESPONSIVE"
    OTHER_ERROR = "OTHER_ERROR"


@dataclass
class ModelResult:
    """Container for a single model's test outcome."""

    status: ModelStatus
    message: str


def _map_error_to_status(exc: Exception) -> ModelStatus:
    """Translate an exception message into a :class:`ModelStatus` value.

    The function performs a case‑insensitive substring search for known HTTP
    error codes and timeout indicators.  Anything that does not match the
    explicit patterns falls back to ``OTHER_ERROR``.
    """

    msg = str(exc).lower()
    if "404" in msg:
        return ModelStatus.NOT_FOUND
    if any(code in msg for code in ("401", "403")):
        return ModelStatus.AUTH_ERROR
    if "429" in msg:
        return ModelStatus.RATE_LIMITED
    if "timeout" in msg:
        return ModelStatus.SLOW_UNRESPONSIVE
    return ModelStatus.OTHER_ERROR


async def test_model(model_name: str) -> ModelResult:
    """Ping *model_name* and return a :class:`ModelResult`.

    The function sends a simple test message to the model via
    :func:`llm_service.get_reply_async`.  Successful replies are marked as
    ``WORKING``; any exception is mapped to a more specific status using the
    ``_map_error_to_status`` helper.
    """

    try:
        test_message = "Hello, respond with 'OK' if you're working"
        response = await llm_service.get_reply_async(
            user_message=test_message,
            model_name=model_name,
        )
        return ModelResult(status=ModelStatus.WORKING, message=response)
    except Exception as exc:  # pragma: no cover – exercised by real API failures
        return ModelResult(status=_map_error_to_status(exc), message=str(exc))


async def main() -> None:
    """Run health checks for a predefined list of models concurrently."""

    models_to_test: List[str] = [
        "meta/llama-3.1-70b-instruct",
        "qwen/qwen3-coder-480b-a35b-instruct",
        "openai/gpt-oss-120b",
    ]

    # Launch all tests at once – ``asyncio.gather`` preserves order.
    tasks = [test_model(name) for name in models_to_test]
    results = await asyncio.gather(*tasks)

    # Build a printable summary dictionary.
    summary = {
        model: {"status": res.status.value, "message": res.message}
        for model, res in zip(models_to_test, results)
    }

    logging.info("Model Test Results:")
    for model, info in summary.items():
        logging.info("%s: %s - %s", model, info["status"], info["message"])


if __name__ == "__main__":
    asyncio.run(main())