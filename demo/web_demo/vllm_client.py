"""Stateless demo requests to independently resident OpenAI-compatible vLLM servers."""
from __future__ import annotations

import json
from pathlib import Path
import re
from urllib.parse import urlsplit

import httpx

from hf_backend import DEFAULT_MODELS
from paths import WEB_ROOT
from regions import encode_png, lite_messages

DEFAULT_SERVICES = WEB_ROOT / "vllm_services.json"


class ServiceError(RuntimeError):
    pass


def load_services(path=DEFAULT_SERVICES):
    services = json.loads(Path(path).read_text())
    if not services or not isinstance(services, dict):
        raise ValueError("The vLLM service configuration must be a nonempty object.")
    for key, service in services.items():
        if key not in DEFAULT_MODELS:
            raise ValueError(f"Unknown model: {key}")
        url = urlsplit(service["base_url"])
        if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError(f"Invalid base_url for {key}.")
        if not service.get("served_model_name"):
            raise ValueError(f"Missing served_model_name for {key}.")
    return services


def build_request(kind, image, masks, boxes, question, task, max_tokens, served_model, image_tokens):
    extra = {"chat_template_kwargs": {"enable_thinking": False},
             "mm_processor_kwargs": {"max_pixels": image_tokens * 32 * 32}}
    if kind == "lite":
        messages = lite_messages(image, boxes, question, task)
        for part in messages[0]["content"]:
            if part["type"] == "image":
                part.update(type="image_url", image_url={"url": encode_png(part.pop("image"))})
    else:
        from vllm_gar_qwen35.request_utils import swift_region_text, to_json_mask
        refs = {int(i) for i in re.findall(r"<Prompt(\d+)>", question)} or set(range(len(masks)))
        messages = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": encode_png(image)}},
            {"type": "text", "text": swift_region_text(question, len(masks), crop_mode="full")},
        ]}]
        extra["mm_processor_kwargs"]["gar_regions"] = {
            "masks": [to_json_mask(mask) if i in refs else None for i, mask in enumerate(masks)]}
    return {"model": served_model, "messages": messages, "temperature": 0,
            "max_tokens": max_tokens, "stream": False, **extra}


class VLLMEngine:
    backend = "vllm"
    active = None  # All configured models stay resident in their own server processes.

    def __init__(self, services=None, image_tokens=4352, client=None):
        self.services = load_services() if services is None else services
        self.models = {key: DEFAULT_MODELS[key] for key in self.services}
        self.image_tokens = image_tokens
        self.client = client or httpx.Client(timeout=httpx.Timeout(1800, connect=5), trust_env=False)

    def close(self):
        self.client.close()

    def status(self):
        from concurrent.futures import ThreadPoolExecutor
        def check(item):
            key, service = item
            try:
                response = self.client.get(service["base_url"].rstrip("/") + "/models", timeout=2)
                response.raise_for_status()
                ids = [entry["id"] for entry in response.json()["data"]]
                ready = service["served_model_name"] in ids
                return key, {"ready": ready, "message": "Ready" if ready else "Service model name mismatch"}
            except Exception:
                return key, {"ready": False, "message": "Service not ready"}
        with ThreadPoolExecutor(max_workers=len(self.services)) as pool:
            return dict(pool.map(check, self.services.items()))

    def generate(self, model_id, image, masks, boxes, question, task, max_tokens):
        service = self.services[model_id]
        payload = build_request(self.models[model_id][1], image, masks, boxes, question, task,
                                max_tokens, service["served_model_name"], self.image_tokens)
        try:
            response = self.client.post(service["base_url"].rstrip("/") + "/chat/completions", json=payload)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise ServiceError(f"{self.models[model_id][0]} returned HTTP {exc.response.status_code}. Check its vLLM logs.") from exc
        except httpx.RequestError as exc:
            raise ServiceError(f"Could not connect to the {self.models[model_id][0]} resident service, or the request timed out. Check vLLM service status.") from exc
        try:
            data = response.json()
            choice = data["choices"][0]
            answer = choice["message"]["content"] or ""
            answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.S).strip()
            if not answer:
                raise ValueError("empty answer")
            return {"answer": answer, "tokens": data.get("usage", {}).get("completion_tokens", 0),
                    "truncated": choice.get("finish_reason") == "length"}
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ServiceError("vLLM returned an empty or invalid response. Check the service logs.") from exc
