from pydantic import BaseModel, Field
from typing import Optional, Literal

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    model: Literal["openai/gpt-oss-120b", "meta/llama-3.1-70b-instruct", "qwen/qwen3-coder-480b-a35b-instruct"] = Field(...)
    conversation_id: Optional[int] = None
    title: Optional[str] = None
    memory: bool = True

class CreateConversationRequest(BaseModel):
    title: Optional[str] = None