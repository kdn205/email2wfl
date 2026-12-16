.PHONY: install check demo api
install:
	uv sync --extra dev
check:
	uv run ruff check .
	uv run pytest -q
	uv run python scripts/check_notebooks.py
demo:
	uv run email-agent seed-jira
	uv run email-agent ingest data/demo/emails.jsonl
api:
	uv run uvicorn email_agent.api:app --host 127.0.0.1 --port 8000
