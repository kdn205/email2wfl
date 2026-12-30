"""Train one PRD task independently; all trains T1–T4. Evaluation/export/final are separate."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from email_agent.config import Settings
from email_agent.training import setup

ALL_STEPS = ('t1', 't2', 't3', 't4')
STEPS = ('import', 'check-fields', 'prepare', *ALL_STEPS, 't2-eval', 't3-eval', 't4-eval', 't5', 'safety', 'merge', 'final')
ML_DEPENDENCIES = {
    't1': ('torch', 'transformers', 'datasets', 'sklearn', 'scipy', 'joblib', 'accelerate'),
    't2': ('torch', 'transformers', 'datasets', 'peft', 'bitsandbytes', 'accelerate'),
    't3': ('torch', 'setfit', 'datasets', 'sklearn'),
    't4': ('torch', 'sentence_transformers', 'datasets', 'sklearn', 'accelerate'),
    't2-eval': (),
    't3-eval': ('torch', 'setfit', 'sklearn'),
    't4-eval': ('torch', 'sentence_transformers', 'sklearn'),
    't5': ('torch', 'transformers', 'setfit', 'sentence_transformers', 'sklearn', 'scipy'),
    'safety': ('torch', 'transformers', 'setfit', 'sentence_transformers'),
    'merge': ('torch', 'transformers', 'peft', 'accelerate'),
    'final': ('torch', 'transformers', 'setfit', 'sentence_transformers', 'sklearn', 'scipy', 'joblib'),
}


def prerequisites(steps, *, download=False, allow_final_test=False):
    """Read-only checks for the selected task; training never needs other task models."""
    from email_agent.training import load_options, require_new_outputs, task_data

    settings = Settings()
    missing = []
    for step in steps:
        files = []
        try:
            if step in ('t1', 't2', 't3', 't4'):
                options = load_options(step)
                task_data(step)
                outputs = [options.output_path] + ([options.baseline_path] if step == 't1' else [])
                require_new_outputs(*outputs)
            elif step in ('import', 'check-fields', 'prepare'):
                registry = json.loads(Path('configs/datasets.v1.json').read_text(encoding='utf-8'))['public_jira']
                output, raw = Path(registry['prepared_output_dir']), Path(registry['raw_output_dir'])
                exported = raw / 'export.manifest.json'
                if step == 'prepare':
                    files += [Path(f'data/raw/{task}.jsonl') for task in ('t2', 't3', 't4', 'benchmark')]
                    if not Path('data/raw/t1.jsonl').is_file():
                        files += [output / 't1.train.jsonl', output / 't1.dev.jsonl']
                elif not download:
                    files += [exported, *(raw / f'{name}.jsonl' for name in registry['repositories'])]
                elif exported.exists():
                    raise ValueError('local Jira data exists; omit --download to reuse it')
                else:
                    missing += [f'import: missing MongoDB Database Tools command {name}'
                                for name in ('mongorestore', 'mongoexport') if shutil.which(name) is None]
            elif step == 'merge':
                options = load_options('t2')
                files.append(Path(options.adapter_path) / 'adapter_config.json')
                require_new_outputs(options.merged_path)
            else:
                config = settings.pipeline()
                files.append(Path('data/raw/safety.jsonl') if step == 'safety' else
                             Path('data/splits/t2/dev.jsonl') if step == 't2-eval' else
                             Path('data/splits/benchmark/test.jsonl') if step == 'final' else
                             Path('data/splits/benchmark/dev.jsonl'))
                artifacts = {'t3-eval': [config.ambiguity_model], 't4-eval': [config.reranker_model]}
                if step in ('t5', 'safety', 'final'):
                    artifacts[step] = [config.intent_model, config.ambiguity_model, config.reranker_model]
                files += [Path(p) for p in artifacts.get(step, [])]
                if step in ('t4-eval', 't5', 'safety', 'final'):
                    files.append(Path(settings.jira_path))
                if step in ('t5', 'final') and 'uncalibrated' in config.version:
                    raise ValueError('tune dev thresholds and select a versioned calibrated config first')
                if step in ('t2-eval', 'final') and settings.ollama_model == settings.ollama_extraction_model:
                    raise ValueError('set a distinct imported OLLAMA_EXTRACTION_MODEL alias after GGUF export')
                if step == 'final':
                    files += [Path('artifacts/frozen.manifest.json'), Path('uv.lock'), Path(config.intent_baseline)]
                    if not allow_final_test or Path('reports/final-test.started.json').exists():
                        raise ValueError('final requires --allow-final-test and an unused one-shot marker')
        except (OSError, ValueError, KeyError) as exc:
            message = str(exc)
            missing.append(message if message.startswith(step + ':') else f'{step}: {message}')
        missing += [f'{step}: missing {path}' for path in files if not path.exists()]
        dependencies = ML_DEPENDENCIES.get(step, ())
        missing += [f'{step}: missing dependency {name}' for name in dependencies if importlib.util.find_spec(name) is None]
        if step == 't2' and importlib.util.find_spec('torch') is not None:
            check = subprocess.run([sys.executable, '-c',
                'import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)'], capture_output=True, text=True)
            if check.returncode:
                missing.append('t2: CUDA GPU unavailable (Linux CUDA and gpu extra required)')
    return missing


def execute(step, *, download=False, allow_final_test=False):
    from email_agent import data_prep, evaluation, training
    from email_agent.research import load_task

    if step == 'import':
        return data_prep.import_public_jira(download=download)
    if step == 'check-fields':
        return data_prep.report_jira_fields()
    if step == 'prepare':
        return data_prep.prepare_splits()
    if step in ('t1', 't2', 't3', 't4'):
        return getattr(training, 'train_' + step)()
    if step == 'merge':
        return training.merge_t2()
    if step in ('t2-eval', 't3-eval', 't4-eval'):
        return evaluation.evaluate_dev(step[:2])
    if step == 't5':
        return evaluation.run_suite(load_task('benchmark'), 'reports/dev-suite')
    if step == 'safety':
        return evaluation.evaluate_safety()
    if step == 'final':
        if not allow_final_test:
            raise ValueError('Final holdout requires --allow-final-test')
        return evaluation.final_test('data/splits/benchmark/test.jsonl')
    raise ValueError(f'Unknown step: {step}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('all', *STEPS))
    parser.add_argument('--check', action='store_true', help='Read-only preflight; no training or network calls')
    parser.add_argument('--download', action='store_true', help='Explicitly download Public Jira v7 from Zenodo (5.8 GB) and restore it; import step only')
    parser.add_argument('--allow-final-test', action='store_true', help='Unlock final only; preserves one-shot marker')
    args = parser.parse_args(argv)
    if args.download and args.step != 'import':
        parser.error('--download is only valid for the explicit import step')
    if args.allow_final_test and args.step != 'final':
        parser.error('--allow-final-test is only valid for final')
    # Script paths are independent of the caller's working directory.
    import os
    os.chdir(ROOT)
    setup()
    steps = ALL_STEPS if args.step == 'all' else (args.step,)
    print('Steps: ' + ' -> '.join(steps), flush=True)
    problems = prerequisites(steps, download=args.download, allow_final_test=args.allow_final_test)
    if problems:
        print('Blocked:\n' + '\n'.join('- ' + problem for problem in problems), file=sys.stderr)
        return 1
    if args.check:
        print('Local prerequisites passed; service availability and model compatibility are not verified.')
        return 0
    if args.step == 'all':
        for step in steps:
            print(f'Running {step}', flush=True)
            result = subprocess.run([sys.executable, str(Path(__file__).resolve()), step], cwd=ROOT)
            if result.returncode:
                print(f'Stopped at {step} (exit {result.returncode})', file=sys.stderr)
                return result.returncode
    else:
        try:
            result = execute(args.step, download=args.download, allow_final_test=args.allow_final_test)
            print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        except Exception as exc:
            print(f'{args.step}: {type(exc).__name__}: {exc}', file=sys.stderr)
            return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
