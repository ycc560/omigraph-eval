from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class ModelCallError(RuntimeError):
    """A provider request failed or returned an unusable response."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        provider_error_code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.provider_error_code = provider_error_code


@dataclass(frozen=True)
class ModelConfig:
    name: str
    provider: str
    endpoint: str
    model: str
    api_key_env: str | None


MODEL_CONFIGS = {
    "qwen": ModelConfig(
        name="qwen",
        provider="dashscope",
        endpoint=os.getenv(
            "DASHSCOPE_BASE_URL",
            "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        ),
        model=os.getenv("QWEN_MODEL", "qwen3.8-flash"),
        api_key_env="DASHSCOPE_API_KEY",
    ),
    "glm": ModelConfig(
        name="glm",
        provider="zhipu",
        endpoint=os.getenv(
            "ZHIPUAI_BASE_URL",
            "https://open.bigmodel.cn/api/paas/v4/chat/completions",
        ),
        model=os.getenv("GLM_MODEL", "glm-4-flash"),
        api_key_env="ZHIPUAI_API_KEY",
    ),
    "ollama": ModelConfig(
        name="ollama",
        provider="ollama",
        endpoint=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11435").rstrip("/")
        + "/api/chat",
        model=os.getenv("OLLAMA_MODEL", "qwen3.5:4b"),
        api_key_env=None,
    ),
}


def call_model(
    model_name: str,
    prompt: str,
    timeout_seconds: int = 90,
) -> tuple[str, str, float]:
    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Unsupported model: {model_name}")

    config = MODEL_CONFIGS[model_name]
    headers = {"Content-Type": "application/json"}
    if config.provider == "ollama":
        payload_object = {
            "model": config.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "format": "json",
            "think": False,
            "options": {"temperature": 0, "num_predict": 300, "num_ctx": 8192},
        }
    else:
        if not config.api_key_env:
            raise RuntimeError(f"Missing API key configuration for {model_name}")
        api_key = os.getenv(config.api_key_env, "").strip()
        if not api_key:
            raise ModelCallError(
                f"Required environment variable {config.api_key_env} is not set"
            )
        headers["Authorization"] = f"Bearer {api_key}"
        payload_object = {
            "model": config.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 300,
        }

    request = Request(
        config.endpoint,
        data=json.dumps(payload_object).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    started = time.perf_counter()
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            response_body = response.read().decode("utf-8")
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        try:
            error_body = json.loads(detail)
        except json.JSONDecodeError:
            error_body = {}
        error_code = error_body.get("code") or error_body.get("type")
        raise ModelCallError(
            f"{model_name} HTTP {exc.code}: {detail}",
            status_code=exc.code,
            provider_error_code=str(error_code) if error_code else None,
        ) from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise ModelCallError(f"{model_name} request failed: {exc}") from exc
    latency_ms = (time.perf_counter() - started) * 1000

    try:
        body = json.loads(response_body)
        if config.provider == "ollama":
            content = body["message"]["content"]
        else:
            content = body["choices"][0]["message"]["content"]
    except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
        raise ModelCallError(f"{model_name} returned an unexpected response schema") from exc
    if not isinstance(content, str) or not content.strip():
        raise ModelCallError(f"{model_name} returned empty message content")

    return content.strip(), config.model, latency_ms


def verify_local_model(model_name: str, timeout_seconds: int = 5) -> None:
    config = MODEL_CONFIGS.get(model_name)
    if not config or config.provider != "ollama":
        return
    tags_endpoint = config.endpoint.rsplit("/api/chat", 1)[0] + "/api/tags"
    try:
        with urlopen(Request(tags_endpoint), timeout=timeout_seconds) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise ModelCallError(
            "Cannot reach local Ollama. Start Ollama and verify its local service."
        ) from exc
    models = body.get("models")
    if not isinstance(body, dict) or not isinstance(body.get("models"), list):
        raise ModelCallError("Ollama returned an unexpected model-list response")
    installed = {
        model.get("name")
        for model in body["models"]
        if isinstance(model, dict) and isinstance(model.get("name"), str)
    }
    if config.model not in installed:
        raise ModelCallError(
            f"Local model {config.model} is not installed. "
            f"Download it with: .\\pull_ollama_model.ps1"
        )
