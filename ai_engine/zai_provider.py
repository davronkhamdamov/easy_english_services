"""Z.AI client setup, tutor chat, and structured response parsing."""

import json
import logging
import re
from typing import Any, Callable, Dict, List, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger("ai_service")


class ZAIChatMessage(BaseModel):
    role: str = Field(..., description="Role: 'system', 'user', or 'assistant'")
    content: str = Field(..., description="Message text")


class ZAIChatResponse(BaseModel):
    response: str = Field(..., description="Generated text response")
    model: str = Field(default="glm-5.3-flash", description="Z.AI Model name used")
    provider: str = Field(default="z.ai", description="AI Provider identifier")


def is_zai_provider(provider: Optional[str]) -> bool:
    return bool(provider and provider.lower() in ("zai", "z.ai", "glm"))


def get_zai_client(api_key: str, *, max_retries: Optional[int] = None) -> Optional[Any]:
    """
    Initializes and returns official Z.AI Python SDK ZaiClient.
    """
    if not api_key:
        return None
    try:
        from zai import ZaiClient
        options = {} if max_retries is None else {"max_retries": max_retries}
        return ZaiClient(api_key=api_key, **options)
    except Exception as e:
        logger.error(f"Failed to initialize ZaiClient: {e}")
        return None


def chat_zai(
    messages: List[Dict[str, str]],
    model: str,
    use_web_search: bool,
    temperature: float,
    max_tokens: int,
    *,
    get_client: Callable[[], Optional[Any]],
) -> str:
    """
    Interacts with Z.AI GLM models for IELTS tutoring, grammar guidance, and general practice.
    Supports Z.AI real-time web search integration.
    """
    client = get_client()
    if not client:
        raise RuntimeError("ZAI_API_KEY is not set or ZaiClient failed to load.")

    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    if use_web_search:
        query = messages[-1]["content"] if messages else "IELTS exam preparation"
        kwargs["tools"] = [{
            "type": "web_search",
            "web_search": {
                "search_query": query,
                "search_result": True,
            }
        }]

    try:
        response = client.chat.completions.create(**kwargs)
        return response.choices[0].message.content
    except Exception as e:
        logger.error(f"Z.AI chat completion failed: {e}")
        raise RuntimeError(f"Z.AI chat error: {str(e)}")


def parse_json_from_response(text: str) -> Dict[str, Any]:
    """Extracts and parses JSON object from AI model text response, handling markdown blocks."""
    if not text or not text.strip():
        return {}
    cleaned = text.strip()
    if "```json" in cleaned:
        cleaned = cleaned.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in cleaned:
        cleaned = cleaned.split("```", 1)[1].split("```", 1)[0].strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r'\{.*\}', cleaned, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise
