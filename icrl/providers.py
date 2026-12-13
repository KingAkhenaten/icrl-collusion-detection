"""Stateless HTTP transports. Credentials only enter the HTTP headers."""

import json
import os
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

ENDPOINTS = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "anthropic": "https://api.anthropic.com/v1/messages",
}
KEYS = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "compatible": "ICRL_API_KEY",
}


class ProviderError(RuntimeError):
    pass


def credential(provider):
    key = os.getenv(KEYS[provider], "").strip()
    if not key and provider in ENDPOINTS:
        raise ProviderError(f"Set {KEYS[provider]} for {provider}.")
    return key


def payload(provider, model, messages, example, limit):
    if provider == "compatible":
        return {"model": model, "messages": messages, "temperature": 0}
    properties = {
        k: {"type": "integer" if type(v) is int else "string"}
        for k, v in example.items()
    }
    if "decision" in properties:
        properties["decision"]["enum"] = ["pass", "fail"]
    schema = {
        "type": "object",
        "properties": properties,
        "required": list(example),
        "additionalProperties": False,
    }
    if provider == "anthropic":
        return {
            "model": model,
            "system": messages[0]["content"],
            "messages": messages[1:],
            "max_tokens": limit,
            "output_config": {"format": {"type": "json_schema", "schema": schema}},
        }
    return {
        "model": model,
        "messages": messages,
        "max_completion_tokens": limit,
        "store": False,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "answer", "strict": True, "schema": schema},
        },
    }


def extract(provider, result):
    if provider == "anthropic":
        if result.get("stop_reason") != "end_turn":
            raise ProviderError(
                "Anthropic did not finish the response. Check the token limit or refusal status."
            )
        text = "".join(b["text"] for b in result["content"] if b["type"] == "text")
    else:
        choice = result["choices"][0]
        if choice.get("finish_reason") not in (None, "stop") or choice["message"].get(
            "refusal"
        ):
            raise ProviderError(
                "Incomplete or refused chat completion. Check the token limit or model."
            )
        text = choice["message"]["content"]
    if not isinstance(text, str) or not text.strip():
        raise ProviderError("No text returned by provider.")
    return text


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def request_json(endpoint, body, provider="compatible"):
    headers = {"Content-Type": "application/json"}
    key = credential(provider)
    if provider in ENDPOINTS and endpoint != ENDPOINTS[provider]:
        raise ProviderError("Native API credentials require the official endpoint.")
    if provider == "anthropic":
        headers.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
    elif key:
        headers["Authorization"] = "Bearer " + key
    req = Request(endpoint, json.dumps(body).encode(), headers)
    try:
        with build_opener(NoRedirect()).open(req, timeout=180) as response:
            return json.load(response)
    except HTTPError as exc:
        raise ProviderError(
            f"{provider} returned HTTP {exc.code}. Check credentials, model access, quota and request settings."
        ) from None
