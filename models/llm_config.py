"""Model specific configuration for the LLM service.

This module defines per‑model settings such as request timeout, rate‑limit,
and health status. The service code imports ``ModelSettings`` to apply these
values when making API calls.
"""

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class _ModelConfig:
    """Configuration for a single model.

    Attributes
    ----------
    timeout: float
        Request timeout in seconds. The Qwen 480B model is known to be slower
        and therefore uses a longer timeout (60 s). Other models use the default
        timeout of 90 s.
    rpm: int
        Requests per minute limit for the model. All models share a common
        limit of 40 RPM as required.
    """

    timeout: float = 90.0
    rpm: int = 40


class ModelSettings:
    """Container for model‑specific configuration.

    The class provides static helper methods to retrieve configuration values
    for a given model identifier. If a model is not explicitly listed, the
    defaults defined in ``_ModelConfig`` are used.
    """

    # Explicit overrides for the three required models
    _overrides: Dict[str, _ModelConfig] = {
        "qwen/qwen3-coder-480b-a35b-instruct": _ModelConfig(timeout=60.0, rpm=40),
        "openai/gpt-oss-120b": _ModelConfig(timeout=90.0, rpm=40),
        "meta/llama-3.1-70b-instruct": _ModelConfig(timeout=90.0, rpm=40),
    }

    @staticmethod
    def get_timeout(model: str) -> float:
        """Return the request timeout for *model* in seconds."""
        return ModelSettings._overrides.get(model, _ModelConfig()).timeout

    @staticmethod
    def get_rpm(model: str) -> int:
        """Return the allowed requests‑per‑minute for *model*."""
        return ModelSettings._overrides.get(model, _ModelConfig()).rpm
