"""
llm_client.py - the only file that talks to Groq.

It asks the model for a JSON answer. We try Groq's strict JSON-schema mode first;
if the API rejects it we fall back to plain JSON mode, and we retry once if the
reply is not valid JSON.
"""
import json
import logging
import re

from groq import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    BadRequestError,
    Groq,
    RateLimitError,
)

from app import config

logger = logging.getLogger(__name__)

# The exact shape we want back. "strict" mode needs every field required
# and additionalProperties set to False.
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {"type": "boolean"},
        "answer": {"type": "string"},
        "evidence": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source_id": {"type": "string"},
                    "quote": {"type": "string"},
                },
                "required": ["source_id", "quote"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["answerable", "answer", "evidence"],
    "additionalProperties": False,
}

RESPONSE_FORMATS = [
    {"type": "json_schema", "json_schema": {"name": "grounded_answer", "strict": True, "schema": ANSWER_SCHEMA}},
    {"type": "json_object"},  # fallback if the schema mode is rejected
]


class LLMError(Exception):
    """A Groq problem with a message that is safe to show to the user."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


def parse_json_reply(content: str | None) -> dict | None:
    """Turn the model's text into a dict. Handles ```json fences and extra text around it."""
    if not content:
        return None
    text = re.sub(r"^```(?:json)?|```$", "", content.strip(), flags=re.MULTILINE).strip()
    for candidate in (text, (re.search(r"\{.*\}", text, re.DOTALL) or [None])[0]):
        if not candidate:
            continue
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and isinstance(data.get("answerable"), bool):
            data["answer"] = data.get("answer") if isinstance(data.get("answer"), str) else ""
            evidence = data.get("evidence")
            data["evidence"] = [
                item
                for item in (evidence if isinstance(evidence, list) else [])
                if isinstance(item, dict) and isinstance(item.get("quote"), str)
            ]
            return data
    return None


def ask_llm(system_prompt: str, user_prompt: str) -> dict:
    """Send the prompts to Groq and return {"answerable", "answer", "evidence"}."""
    if not config.GROQ_API_KEY:
        raise LLMError("GROQ_API_KEY is missing. Add it to your .env file and restart.", 500)

    client = Groq(api_key=config.GROQ_API_KEY)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    try:
        for response_format in RESPONSE_FORMATS:
            for _attempt in range(2):  # one retry if the JSON is broken
                try:
                    response = client.chat.completions.create(
                        model=config.GROQ_MODEL,
                        messages=messages,
                        temperature=0,  # no creativity: we want the same answer every time
                        max_completion_tokens=4096,  # reasoning tokens count too
                        response_format=response_format,
                        extra_body={"reasoning_effort": "low"},  # openai/gpt-oss supports low/medium/high
                    )
                except BadRequestError as error:
                    logger.warning("Groq rejected format %s: %s", response_format["type"], error)
                    break  # try the next response format
                # Only the final message is used. Any reasoning text is ignored on purpose.
                result = parse_json_reply(response.choices[0].message.content)
                if result is not None:
                    return result
                logger.warning("Groq returned invalid JSON, retrying")
    except AuthenticationError as error:
        raise LLMError("Groq rejected your API key. Check GROQ_API_KEY in .env.", 502) from error
    except RateLimitError as error:
        raise LLMError("Groq rate limit reached. Wait a moment and try again.", 429) from error
    except APIConnectionError as error:
        raise LLMError("Could not reach Groq. Check your internet connection.", 502) from error
    except APIStatusError as error:
        raise LLMError(f"Groq returned an error (status {error.status_code}).", 502) from error

    raise LLMError("The model returned an unreadable answer. Please ask again.", 502)
