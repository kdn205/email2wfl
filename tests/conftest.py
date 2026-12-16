import json
from pathlib import Path

import pytest

from email_agent.config import Settings
from email_agent.schemas import Email
from email_agent.service import AgentService


@pytest.fixture
def emails():
    return [Email.model_validate_json(line) for line in Path("data/demo/emails.jsonl").read_text().splitlines()]


@pytest.fixture
def service(tmp_path):
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'state.db'}", runtime_mode="demo",
                        jira_path=str(tmp_path / "jira.json"), audit_path=str(tmp_path / "audit.jsonl"),
                        api_token="test-reviewer-secret")
    svc = AgentService(settings)
    svc.jira.seed(json.loads(Path("data/demo/jira.json").read_text()))
    return svc
