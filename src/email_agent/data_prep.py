"""Prepare imported email intent rows without leaking exact duplicates across splits."""
import hashlib
from collections import defaultdict

SPLIT_PRIORITY = {"train": 0, "validation": 1, "dev": 1, "test": 2}


def prepare_email_intent(raw, config, revision):
    """Keep each normalized-text group in its highest holdout split; quarantine label conflicts.

    Original rows/split membership are never mutated or reassigned. Deduplication removes
    lower-priority copies and keeps the first original row in the winning split. Exact
    hashes are provisional clusters, not evidence that semantic near-duplicates are absent.
    """
    unknown = set(raw) - SPLIT_PRIORITY.keys()
    if unknown:
        raise ValueError(f"Unknown split(s): {sorted(unknown)}; declare their holdout priority explicitly")
    mapping, review_intents = config["label_mapping"], set(config["review_intents"])
    splits = sorted(raw, key=lambda name: (SPLIT_PRIORITY[name], name))
    prepared = {split: {"supervised": [], "needs_review": []} for split in splits}
    stats = {split: {"raw": 0, "supervised": 0, "needs_review": 0,
                     "cross_split_removed": 0, "within_split_removed": 0, "conflict_removed": 0}
             for split in splits}
    groups = defaultdict(list)
    for split in splits:
        for index, row in enumerate(raw[split]):
            text, intent = row[config["text_column"]], row[config["intent_column"]]
            if intent not in mapping and intent not in review_intents:
                raise ValueError(f"Unknown intent: {intent!r}; update mapping explicitly")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Empty/non-string text in {split} row {index}")
            digest = hashlib.sha256(" ".join(text.split()).casefold().encode()).hexdigest()
            row_id = f"hf-{split}-{index:06d}"
            record = {"id": row_id, "email_id": row_id, "text": text, "source_intent": intent,
                      "label": mapping.get(intent), "source_dataset": config["dataset_id"],
                      "source_revision": revision, "source_split": split, "source_index": index,
                      "content_hash": digest, "cluster_id": "email-intent:" + digest,
                      "source_ids": [f"{config['dataset_id']}@{revision}:{split}:{index}"]}
            groups[digest].append(record)
            stats[split]["raw"] += 1

    discarded, conflicts = [], []
    for digest, records in groups.items():
        targets = {record["label"] if record["label"] is not None else "REVIEW:" + record["source_intent"]
                   for record in records}
        if len(targets) > 1:
            conflicts.extend(dict(record, quarantine_reason="conflicting_target_labels") for record in records)
            for record in records:
                stats[record["source_split"]]["conflict_removed"] += 1
            continue
        winner_split = max({record["source_split"] for record in records},
                           key=lambda split: (SPLIT_PRIORITY[split], split))
        winner = next(record for record in records if record["source_split"] == winner_split)
        category = "supervised" if winner["label"] is not None else "needs_review"
        prepared[winner_split][category].append(winner)
        stats[winner_split][category] += 1
        for record in records:
            if record is winner:
                continue
            reason = "within_split_removed" if record["source_split"] == winner_split else "cross_split_removed"
            stats[record["source_split"]][reason] += 1
            discarded.append({"email_id": record["email_id"], "source_split": record["source_split"],
                              "content_hash": digest, "reason": reason,
                              "kept_email_id": winner["email_id"], "kept_split": winner_split})

    # Preserve original row order within each emitted split/category.
    for categories in prepared.values():
        for records in categories.values():
            records.sort(key=lambda record: record["source_index"])
    report = {"policy": "test > validation/dev > train; keep first within winner split; never move rows",
              "normalization": "whitespace collapse + casefold",
              "stats": stats, "discarded": discarded, "conflicts": conflicts,
              "near_duplicate_clusters_verified": False}
    return prepared, report


def import_email_intent(*, download=False):
    """Reuse local HF data; network access requires explicit opt-in."""
    import json
    from pathlib import Path
    from .research import write_jsonl

    config = json.loads(Path('configs/datasets.v1.json').read_text())['t1']
    raw_dir, output = Path(config['raw_output_dir']), Path(config['prepared_output_dir'])
    manifest_path = output / 'manifest.json'
    if manifest_path.exists() and not download:
        manifest = json.loads(manifest_path.read_text())
        if manifest['dataset_id'] != config['dataset_id'] or manifest['mapping'] != config['label_mapping']:
            raise ValueError('Local HF manifest differs from registry; inspect before reimporting')
        for split in manifest['stats']:
            for path in [raw_dir / f'{split}.jsonl', output / f'{split}.supervised.jsonl',
                         output / f'{split}.needs_review.jsonl']:
                if not path.is_file():
                    raise ValueError(f'Missing local HF output: {path}')
        return manifest
    if not download:
        raise ValueError('No local HF manifest; use import --download to download explicitly')
    if manifest_path.exists() or raw_dir.exists() and any(raw_dir.iterdir()):
        raise ValueError('HF data already exists; reuse local import instead of overwriting it')
    from datasets import load_dataset
    from huggingface_hub import HfApi

    revision = HfApi().dataset_info(config['dataset_id'], revision=config['revision']).sha
    raw = load_dataset(config['dataset_id'], revision=revision)
    prepared, report = prepare_email_intent(raw, config, revision)
    for split, dataset in raw.items():
        write_jsonl(raw_dir / f'{split}.jsonl', dataset)
        for category, rows in prepared[split].items():
            write_jsonl(output / f'{split}.{category}.jsonl', rows)
    for name, rows in [('deduplication', report['discarded']), ('conflicting_labels', report['conflicts'])]:
        write_jsonl(output / f'{name}.jsonl', rows)
    manifest = {'dataset_id': config['dataset_id'], 'revision': revision,
                'mapping': config['label_mapping'], 'review_intents': sorted(config['review_intents']),
                'deduplication_policy': report['policy'], 'normalization': report['normalization'],
                'stats': report['stats'], 'discarded_rows': len(report['discarded']),
                'quarantined_rows': len(report['conflicts']), 'near_duplicate_clusters_verified': False}
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def hf_t1_rows(benchmark):
    """Provisional T1 split; source test/review rows never become training labels."""
    import json
    from pathlib import Path
    from .research import read_jsonl

    config = json.loads(Path('configs/datasets.v1.json').read_text())['t1']
    output = Path(config['prepared_output_dir'])
    reserved_ids = {r['id'] for r in benchmark}
    reserved_clusters = {r['cluster_id'] for r in benchmark}
    reserved_sources = {key for r in benchmark for key in r['source_ids']}
    rows = []
    for source_split, split in [('train', 'train'), ('validation', 'dev')]:
        for row in read_jsonl(output / f'{source_split}.supervised.jsonl'):
            if (row['id'] in reserved_ids or row['cluster_id'] in reserved_clusters or
                    reserved_sources.intersection(row['source_ids'])):
                continue
            rows.append(dict(row, split=split))
    return rows


def prepare_splits():
    """Validate every task before writing any output; never generate missing labels."""
    import json
    from pathlib import Path
    from .research import assert_no_leakage, dataset_digest, read_jsonl, write_jsonl
    from .schemas import BugRecord, Email, State
    from .tasks import clean_email, evidence_verify

    required = {task: Path(f'data/raw/{task}.jsonl') for task in ['t2', 't3', 't4', 'benchmark']}
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise ValueError(
            'Full pipeline preparation requires reviewed inputs:\n- ' + '\n- '.join(missing) +
            '\nT1 can use local processed HF Email Intent when data/raw/t1.jsonl is absent. '
            'HF intent labels do not supply T2/T3 annotations, a T4 issue corpus or benchmark labels. '
            'Prepare these inputs before retrying; no splits were written.'
        )
    tasks = {task: read_jsonl(path) for task, path in required.items()}
    t1_path = Path('data/raw/t1.jsonl')
    tasks['t1'] = read_jsonl(t1_path) if t1_path.exists() else hf_t1_rows(tasks['benchmark'])
    groups = {'train': [], 'dev': [], 'test': []}
    for task, rows in tasks.items():
        for row in rows:
            if not isinstance(row.get('source_ids'), list) or not row['source_ids']:
                raise ValueError(f'{task}: missing source_ids')
            split = row['split']
            allowed = {'dev', 'test'} if task == 'benchmark' else {'train', 'dev'}
            if split not in allowed:
                raise ValueError(f'{task}: invalid split {split}')
            groups[split].append(dict(row, id=task + ':' + row['id']))
            if task in {'t2', 'benchmark'}:
                email = clean_email(Email.model_validate(row['email']))
                state = State(email=email, bug_record=BugRecord.model_validate(row['bug_record']))
                if not evidence_verify(state).passed:
                    raise ValueError(f'{task}: unsupported quote in {row["id"]}')
                if email.source_issue_key and not email.retrieval_cutoff:
                    raise ValueError('Source issue requires historical cutoff')
            if task == 't1' and (row['label'] not in {'BUG_REPORT', 'NOT_BUG_REPORT'} or
                                 split == 'train' and row.get('threshold_only')):
                raise ValueError('Invalid T1 training label')
            if task == 't3' and row['label'] not in {'CLEAR', 'AMBIGUOUS'}:
                raise ValueError('Invalid T3 label')
            if task == 't4' and row['label'] not in {0, 1}:
                raise ValueError('Invalid T4 label')
    assert_no_leakage(groups)
    benchmark = tasks['benchmark']
    if sum(r['split'] == 'dev' for r in benchmark) != 60 or sum(r['split'] == 'test' for r in benchmark) != 140:
        raise ValueError('Benchmark requires exactly 60 dev / 140 test rows')
    for task in ['t1', 't2', 't3', 't4']:
        if not all(any(r['split'] == split for r in tasks[task]) for split in ['train', 'dev']):
            raise ValueError(f'{task}: requires nonempty train and dev')
    manifest = {}
    for task, rows in tasks.items():
        for split in ['train', 'dev', 'test']:
            selected = [r for r in rows if r['split'] == split]
            if selected:
                write_jsonl(f'data/splits/{task}/{split}.jsonl', selected)
                manifest[f'{task}/{split}'] = {'n': len(selected), 'sha256': dataset_digest(selected)}
    Path('data/splits/manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest
