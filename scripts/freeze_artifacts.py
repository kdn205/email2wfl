"""Freeze calibrated dev artifacts and actual Ollama model digests before the final holdout."""
import importlib.metadata
import json
from pathlib import Path

import httpx

from email_agent.config import Settings
from email_agent.research import file_digest

settings = Settings(runtime_mode='model')
config = settings.pipeline()
if 'uncalibrated' in config.version:
    raise SystemExit('Calibrate dev thresholds and create a versioned config first')
paths = [Path(p) for p in [config.intent_model, config.intent_baseline,
                          config.ambiguity_model, config.reranker_model, settings.config_path,
                          'prompts', 'uv.lock']]
files = []
for path in paths:
    if not path.exists():
        raise SystemExit(f'Missing freeze input: {path}')
    files.extend(sorted(path.rglob('*')) if path.is_dir() else [path])
response = httpx.get(settings.ollama_base_url.rstrip('/') + '/api/tags', timeout=10)
response.raise_for_status()
models = {m['name']:m['digest'] for m in response.json()['models']}
aliases = {settings.ollama_model, settings.ollama_extraction_model}
if not aliases <= models.keys():
    raise SystemExit('Pull/import all Ollama model aliases before freezing')
manifest = {'config_digest':config.digest, 'files':{str(p):file_digest(p) for p in files if p.is_file()},
            'ollama_models':{alias:models[alias] for alias in sorted(aliases)},
            'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()}}
output = Path('artifacts/frozen.manifest.json')
output.parent.mkdir(exist_ok=True)
with output.open('x') as stream:
    json.dump(manifest, stream, indent=2)
print(f'Frozen artifact manifest: {output}')
