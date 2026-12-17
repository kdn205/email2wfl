import pytest

from test_support import make_emails, make_issues

from email_agent.config import Settings
from email_agent.service import AgentService


@pytest.fixture
def emails():
    return make_emails()


@pytest.fixture
def service(tmp_path):
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'state.db'}", runtime_mode="demo",
                        jira_path=str(tmp_path / "jira.json"), audit_path=str(tmp_path / "audit.jsonl"),
                        api_token="test-reviewer-secret")
    svc = AgentService(settings)
    svc.jira.seed(make_issues())
    return svc
