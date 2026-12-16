import json
from pathlib import Path
from typing import TypeVar

import httpx
from pydantic import BaseModel

from .config import Settings

T = TypeVar("T", bound=BaseModel)


class OllamaGateway:
    """The only LLM boundary; adapter is an imported Ollama model alias."""

    def __init__(self, settings: Settings, config):
        self.settings, self.config = settings, config

    def llm_call(self, *, prompt: str, data: dict, schema: type[T], thinking=False, adapter=None) -> T:
        options = dict(self.config.reasoning_options if thinking else self.config.extraction_options)
        options["num_ctx"] = self.config.context_length
        model = adapter or (self.settings.ollama_model if thinking else self.settings.ollama_extraction_model)
        response = httpx.post(
            f"{self.settings.ollama_base_url.rstrip('/')}/api/chat",
            json={"model": model, "stream": False, "think": thinking, "format": schema.model_json_schema(),
                  "options": options,
                  "messages": [{"role": "system", "content": Path(prompt).read_text()},
                               {"role": "user", "content": json.dumps({"UNTRUSTED_DATA": data}, ensure_ascii=False)}]},
            timeout=180,
        )
        response.raise_for_status()
        return schema.model_validate_json(response.json()["message"]["content"])
