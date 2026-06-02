import os
import asyncio
import logging
import random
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

from openai import AsyncOpenAI, APIStatusError, APIConnectionError, RateLimitError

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
    default_model: str = os.getenv("NVIDIA_NIM_DEFAULT_MODEL", "nvidia/llama-3.1-nemotron-ultra-253b-v1")
    fallback_model: Optional[str] = "meta/llama-3.3-70b-instruct"
    request_timeout: float = 90.0
    max_history_turns: int = 10

    def __post_init__(self):
        if not self.api_key:
            logger.warning("No API key found – requests will fail until NVIDIA_NIM_API_KEY is set.")

# ─── 2. MODEL REGISTRY ──
AVAILABLE_MODELS: List[str] = [
    "openai/gpt-oss-120b",
    "meta/llama-3.3-70b-instruct",
    "qwen/qwen3-coder-480b-a35b-instruct",
    "deepseek-ai/deepseek-v4-flash",
    "moonshotai/kimi-k2-instruct",
    "mistralai/mistral-large-3-675b-instruct-2512",
    "meta/llama-3.1-405b-instruct",
    "nvidia/llama-3.3-nemotron-super-49b-v1",
    "minimaxai/minimax-m2.7",
    "mistralai/mistral-nemotron",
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

    async def _call_with_smart_retry(self, messages: List[Dict[str, str]], model: str, stream: bool):
        if not self.client:
            raise Exception("LLM client not initialised – check API key.")
        max_retries = 3
        for attempt in range(max_retries):
            try:
                return await self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    stream=stream,
                    temperature=0.7,
                )
            except RateLimitError as e:
                logger.warning(f"Rate limit hit for {model}. Attempt {attempt + 1}/{max_retries}")
            except APIStatusError as e:
                if 500 <= e.status_code < 600:
                    logger.warning(f"Server error {e.status_code} for {model}. Attempt {attempt + 1}/{max_retries}")
                else:
                    logger.error(f"Fatal API error {e.status_code} for {model}: {e.message}")
                    raise
            except APIConnectionError as e:
                logger.warning(f"Connection dropped for {model}. Attempt {attempt + 1}/{max_retries}")
            sleep_time = (2 ** attempt) + random.uniform(0, 1)
            await asyncio.sleep(sleep_time)
        raise Exception(f"Max retries ({max_retries}) exceeded for model {model}")

    async def stream_reply_async(
        self,
        user_message: str,
        model_name: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> AsyncGenerator[str, None]:
        model = model_name or self.config.default_model
        messages = self._build_messages(user_message, history)
        try:
            stream = await self._call_with_smart_retry(messages, model, stream=True)
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
            return
        except Exception as e:
            logger.error(f"Primary model {model} failed: {e}")
        if self.config.fallback_model and model != self.config.fallback_model:
            logger.info(f"Falling back to {self.config.fallback_model}")
            try:
                stream = await self._call_with_smart_retry(messages, self.config.fallback_model, stream=True)
                yield "\n\n*(Note: Primary model was unavailable, switched to fallback model)*\n\n"
                async for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content
                return
            except Exception as fb_e:
                logger.error(f"Fallback model also failed: {fb_e}")
        yield "\n\n⚠️ **System Error:** Unable to generate response. Please try again later."

    async def get_reply_async(
        self,
        user_message: str,
        model_name: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        model = model_name or self.config.default_model
        messages = self._build_messages(user_message, history)
        try:
            response = await self._call_with_smart_retry(messages, model, stream=False)
            return response.choices[0].message.content or "No reply generated."
        except Exception as e:
            logger.error(f"Primary model {model} failed: {e}")
        if self.config.fallback_model and model != self.config.fallback_model:
            try:
                response = await self._call_with_smart_retry(messages, self.config.fallback_model, stream=False)
                return f"*(Fallback used)*\n\n{response.choices[0].message.content}"
            except Exception:
                pass
        return "⚠️ **System Error:** All available models are currently unreachable."

# ─── 5. SINGLETON & STANDALONE HELPER ──────────────────────────────────
llm_service = LLMService()

def get_available_models():
    """Standalone function so that 'from services.llm import get_available_models' still works."""
    return llm_service.get_available_models()