"""Check actual Ollama/DB dependencies without creating tickets or downloading models."""
import json

import httpx
from sqlalchemy import text

from email_agent.config import Settings
from email_agent.storage import Store

settings = Settings()
store = Store(settings.database_url, settings.audit_path)
with store.engine.connect() as connection:
    assert connection.execute(text('SELECT 1')).scalar() == 1
print('Database connection: OK')
response = httpx.get(settings.ollama_base_url.rstrip('/') + '/api/tags', timeout=10)
response.raise_for_status()
models = response.json()['models']
names = {m['name'] for m in models}
for alias in {settings.ollama_model, settings.ollama_extraction_model}:
    if alias not in names:
        raise SystemExit(f'Model not installed: {alias}; pull/import it first')
    print(json.dumps(next(m for m in models if m['name'] == alias), indent=2))
print('Ollama model aliases: OK; model manifest above should be retained for research')
