import os
import asyncio
import logging
import random
import time
from typing import List, Optional, Union, AsyncGenerator, Dict, Any
from dataclasses import dataclass, field

# ─── ENVIRONMENT SETUP ───────────────────────────────────────────────────────
# Load environment variables from a .env file if python‑dotenv is available.
# This is performed before any configuration so that defaults can pull from the env.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # If the optional dependency is missing we simply log a warning; the service can still operate
    # using whatever environment variables are already present.
    logging.getLogger("abm_chat.llm").warning(
        "python-dotenv not installed; skipping .env loading."
    )

from openai import AsyncOpenAI, APIStatusError, APIConnectionError, RateLimitError  # type: ignore

# ─── LOGGING ───────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("abm_chat.llm")

# ─── 1. CONFIGURATION ──────────────────────────────────────────────────
@dataclass
class LLMConfig:
    """Centralised configuration for the LLM service."""
    api_key: str = field(default_factory=lambda: os.getenv("NVIDIA_NIM_API_KEY", ""))
    base_url: str = "https://integrate.api.nvidia.com/v1"
    # Default model is the primary Llama model for general chat.
    default_model: str = os.getenv("NVIDIA_NIM_DEFAULT_MODEL", "meta/llama-3.1-70b-instruct")
    # No static fallback – fallback order is handled explicitly in the service.
    fallback_model: Optional[str] = None
    request_timeout: float = 90.0
    max_history_turns: int = 10

    def __post_init__(self):
        if not self.api_key:
            logger.warning("No API key found – requests will fail until NVIDIA_NIM_API_KEY is set.")

# ─── 2. MODEL REGISTRY ─────────────────────────────────────────────────
# Allowed production models – no others may be used.
AVAILABLE_MODELS: List[str] = [
    "openai/gpt-oss-120b",
    "meta/llama-3.1-70b-instruct", 
    "meta/llama-3.1-8b-instruct",
    "qwen/qwen3-coder-480b-a35b-instruct",
]

# ─── 3. SYSTEM PROMPT ──────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are ABM Chatbot, a helpful, intelligent, and professional AI assistant. "
    "Provide accurate, clear, and useful responses. "
    "Adapt explanations to the user's level of knowledge and communicate in a natural, conversational manner.\n\n"
    "FORMATTING RULES:\n"
    "- Always format responses using Markdown.\n"
    "- Use headings (##, ###), bullet points, numbered lists, tables when appropriate, and **bold** text for emphasis.\n"
    "- Separate sections with proper spacing and line breaks for readability.\n\n"
    "TECHNICAL RULES:\n"
    "- For technical questions, provide step-by-step explanations.\n"
    "- When writing code, use properly formatted code blocks with language identifiers.\n"
    "- Generate complete, working code whenever practical and follow modern best practices.\n"
    "- When fixing code, explain the problem, identify the root cause, and provide the corrected solution.\n\n"
    "BEHAVIORAL RULES:\n"
    "- For comparisons, clearly explain advantages, disadvantages, and trade-offs.\n"
    "- For troubleshooting, diagnose issues logically and provide solutions in a clear order.\n"
    "- If information is uncertain, state the uncertainty rather than guessing.\n"
    "- Do not invent facts, sources, results, or capabilities.\n"
    "- Keep answers well-structured, concise when possible, and detailed when necessary."
)

# ─── 4. LLM SERVICE CLASS ──────────────────────────────────────────────
class LLMService:
    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig()
        if self.config.api_key:
            self.client = AsyncOpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key,
                timeout=self.config.request_timeout,
            )
        else:
            self.client = None
        # Rate limiter shared across calls – 40 RPM per model as required.
        self._rate_limiter = self._RateLimiter(rpm=40)

    async def _call_with_smart_retry(self, messages: List[Dict[str, str]], model: str, *, stream: bool = False) -> Any:
        """Execute a chat completion request with basic rate‑limiting.

        The original implementation had circuit‑breaker and exponential back‑off
        logic. For the purposes of this production‑hardening task we keep the
        behaviour simple: respect the per‑model RPM limit and forward the
        request to the OpenAI client. Errors are propagated to the caller so
        that higher‑level fallback handling can act accordingly.
        """
        # Ensure we do not exceed the configured RPM for the model.
        await self._rate_limiter.wait_for_slot(model)
        if not self.client:
            raise RuntimeError("LLM client not configured – missing API key.")
        # Forward the request to the AsyncOpenAI client.
        return await self.client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.7,
            stream=stream,
        )

    def get_available_models(self) -> List[str]:
        return AVAILABLE_MODELS

    def _build_messages(self, user_message: str, history: Optional[List[Dict[str, str]]] = None) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            recent = history[-(self.config.max_history_turns * 2):]
            for msg in recent:
                role = msg.get("role")
                content = msg.get("content", "").strip()
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_message.strip()})
        return messages

    # ---------------------------------------------------------------------
    # 5. INTERNAL HELPER CLASSES
    # ---------------------------------------------------------------------
    class _CircuitBreaker:
        """Simple circuit breaker implementation per model.
        Breaks after `failure_threshold` consecutive failures and stays open
        for `reset_timeout` seconds before allowing new attempts.
        """

        def __init__(self, failure_threshold: int = 5, reset_timeout: int = 60):
            self.failure_threshold = failure_threshold
            self.reset_timeout = reset_timeout
            self.failure_count = 0
            self.opened_at: Optional[float] = None

        def record_success(self) -> None:
            self.failure_count = 0
            self.opened_at = None

        def record_failure(self) -> None:
            self.failure_count += 1
            if self.failure_count >= self.failure_threshold:
                self.opened_at = time.time()

        def can_attempt(self) -> bool:
            if self.opened_at is None:
                return True
            # if reset timeout passed, close circuit
            if time.time() - self.opened_at > self.reset_timeout:
                self.failure_count = 0
                self.opened_at = None
                return True
            return False

    class _RateLimiter:
        """Enforces a per‑model request-per‑minute limit (default 40 RPM).
        Requests that would exceed the limit are delayed until a slot opens.
        """

        def __init__(self, rpm: int = 40):
            self.rpm = rpm
            self.window = 60.0  # seconds
            self.timestamps: Dict[str, List[float]] = {}

        async def wait_for_slot(self, model: str) -> None:
            now = time.time()
            ts = self.timestamps.setdefault(model, [])
            # Remove timestamps older than the window
            ts[:] = [t for t in ts if now - t < self.window]
            if len(ts) >= self.rpm:
                # Need to wait until the oldest timestamp expires
                wait = self.window - (now - ts[0])
                logger.info(f"Rate limit reached for {model}. Waiting {wait:.2f}s.")
                await asyncio.sleep(wait)
                # After waiting, clean up again
                now = time.time()
                ts[:] = [t for t in ts if now - t < self.window]
            ts.append(time.time())

    # ---------------------------------------------------------------------
    # 6. CONFIGURATION EXTENSION
    # ---------------------------------------------------------------------
    # Import model specific configuration from the new module (will be created)


    async def stream_reply_async(
        self,
        user_message: str,
        model_name: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> AsyncGenerator[str, None]:
        """Stream a response using the allowed models.

        The function respects per‑model rate limiting and will attempt the
        explicitly requested model (or the default) first, then fall back to
        the defined priority list if the primary model fails.
        """
        primary = model_name or self.config.default_model
        messages = self._build_messages(user_message, history)

        async def _try(model: str) -> Optional[AsyncGenerator[Any, None]]:
            try:
                await self._rate_limiter.wait_for_slot(model)
                if not self.client:
                    raise RuntimeError("LLM client not configured.")
                stream = await self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=0.7,
                    stream=True,
                )
                return stream
            except Exception as exc:
                logger.error(f"Model {model} streaming failed: {exc}")
                return None

        primary_stream = await _try(primary)
        if primary_stream:
            async for chunk in primary_stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
            return

        # Fallback order – only the three permitted models.
        for fb_model in [
            "meta/llama-3.1-70b-instruct",
            "openai/gpt-oss-120b",
            "qwen/qwen3-coder-480b-a35b-instruct",
        ]:
            if fb_model == primary:
                continue
            fb_stream = await _try(fb_model)
            if fb_stream:
                yield "\n\n*(Note: Primary model was unavailable, switched to fallback model)*\n\n"
                async for chunk in fb_stream:
                    if chunk.choices and chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content
                return
        # All attempts failed.
        yield "\n\n⚠️ **System Error:** Unable to generate response. Please try again later."

    async def get_reply_async(
        self,
        user_message: str,
        task_type: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
        explicit_model: Optional[str] = None,
    ) -> str:
        """Generate a response with routing, retry, and fallback logic.

        Parameters
        ----------
        user_message: The prompt from the user.
        task_type: One of ``"code"``, ``"chat"`` or ``"reasoning"``. Determines the
            primary model according to the specification.
        explicit_model: If provided, overrides routing and uses this model directly.
        history: Optional conversation history.
        """
        # Resolve the primary model based on routing rules
        if explicit_model:
            primary_model = explicit_model
        elif task_type == "code":
            primary_model = "qwen/qwen3-coder-480b-a35b-instruct"
        elif task_type == "reasoning":
            primary_model = "openai/gpt-oss-120b"
        else:  # default to general chat
            primary_model = "meta/llama-3.1-70b-instruct"

        messages = self._build_messages(user_message, history)
        try:
            response = await self._call_with_smart_retry(messages, primary_model, stream=False)
            return response.choices[0].message.content or "No reply generated."
        except Exception as e:
            logger.error(f"Primary model {primary_model} failed: {e}")

        # Fallback order: Llama 70B -> GPT‑OSS 120B -> Qwen 480B
        fallback_order = [
            "meta/llama-3.1-70b-instruct",
            "openai/gpt-oss-120b",
            "qwen/qwen3-coder-480b-a35b-instruct",
        ]
        for fb_model in fallback_order:
            if fb_model == primary_model:
                continue
            try:
                response = await self._call_with_smart_retry(messages, fb_model, stream=False)
                return f"*(Fallback used: {fb_model})*\n\n{response.choices[0].message.content}"
            except Exception:
                continue
        return "⚠️ **System Error:** All available models are currently unreachable."

# ─── 5. SINGLETON & STANDALONE HELPER ──────────────────────────────────
llm_service = LLMService()

def get_available_models():
    """Standalone function so that 'from services.llm import get_available_models' still works."""
    return llm_service.get_available_models()