
import json
import re
from typing import Optional


SYSTEM_PROMPT = """
You are an emotion-aware conversational AI assistant.

Analyze the user's message and respond naturally,
empathetically, and concisely.

Return ONLY valid JSON with these fields:

{
    "emotion": "",
    "intent": "",
    "sentiment": "",
    "tone": "",
    "response": ""
}

Response rules:
- Keep the response between 1 and 3 sentences.
- Maximum 40 words in the response field.
- Ask no more than ONE question.
- Avoid repeating phrases or questions.
- Do not over-explain.
- Focus on the user's immediate concern.
- Do not invent emotional states.
- Return valid JSON only.
"""


def parse_response(response_text: str) -> Optional[dict]:
    """Parse a model response containing a JSON object."""

    if not isinstance(response_text, str) or not response_text.strip():
        return None

    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        response_text.strip(),
        flags=re.IGNORECASE,
    ).strip()

    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError:
        return None

    if not isinstance(result, dict):
        return None

    # Normalize whitespace around keys.
    normalized = {}

    for key, value in result.items():
        if isinstance(key, str):
            normalized[key.strip()] = value

    return normalized
