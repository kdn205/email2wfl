.PHONY: install check api
install:
	uv sync --extra dev
check:
	uv run ruff check .
	uv run pytest -q
	uv run python scripts/check_notebooks.py
api:
	uv run uvicorn email_agent.api:app --host 127.0.0.1 --port 8000
