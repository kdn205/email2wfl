import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class PipelineConfig(BaseModel):
    version: str
    seed: int
    intent_threshold: float = Field(ge=0, le=1)
    intent_delta: float = Field(ge=0, le=1)
    duplicate_threshold: float = Field(ge=0, le=1)
    duplicate_delta: float = Field(ge=0, le=1)
    max_agent_rounds: int = Field(ge=1, le=3)
    required_fields: list[str]
    project: str
    allowed_projects: list[str]
    issue_type: str
    allowed_issue_types: list[str]
    allowed_priorities: list[str]
    intent_model: str
    intent_baseline: str
    ambiguity_model: str
    embedding_model: str
    reranker_model: str
    context_length: int
    quantization: str
    extraction_options: dict
    reasoning_options: dict
    training: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid_fields(self):
        fields = {"summary", "steps_to_reproduce", "expected_result", "actual_result", "environment",
                  "component", "affects_version"}
        if not self.required_fields or not set(self.required_fields) <= fields:
            raise ValueError("Invalid required fields")
        return self

    @property
    def digest(self):
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    database_url: str = "sqlite:///.runtime/agent.db"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3.5:4b"
    ollama_extraction_model: str = "qwen3.5:4b"
    runtime_mode: str = "demo"
    intent_backend: str = "distilbert"
    retrieval_backend: str = "hybrid"
    config_path: str = "configs/pipeline.v1.json"
    jira_path: str = ".runtime/jira.json"
    audit_path: str = ".runtime/audit.jsonl"
    api_token: str = ""

    def pipeline(self):
        return PipelineConfig.model_validate(json.loads(Path(self.config_path).read_text()))
