"""Import Public Jira v7 from Zenodo and prepare T1 without leaking clusters across splits."""
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

SPLITS = ('train', 'dev', 'test')
REGISTRY = Path('configs/datasets.v1.json')
RESTORE_DB = 'email2wfl_public_jira_v7'
# User records, comments and changelogs are left out of the export.
EXPORT_FIELDS = ('summary', 'description', 'issuetype', 'status', 'resolution', 'priority',
                 'environment', 'versions', 'components', 'created', 'issuelinks')


def _registry():
    return json.loads(REGISTRY.read_text(encoding='utf-8'))


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def _warn(message):
    print('WARNING: ' + message, file=sys.stderr, flush=True)


def _name(value):
    return value.get('name') if isinstance(value, dict) else value


def _filled(value):
    if isinstance(value, dict):
        return any(_filled(item) for item in value.values())
    if isinstance(value, list):
        return any(_filled(item) for item in value)
    return bool(value.strip()) if isinstance(value, str) else value is not None


def _created(value):
    """Parse a Jira or MongoDB extended JSON timestamp; None when missing or invalid."""
    if isinstance(value, dict):
        value = value.get('$date')
    if isinstance(value, dict):
        value = int(value['$numberLong'])
    try:
        if isinstance(value, int):
            return datetime.fromtimestamp(value / 1000, timezone.utc)
        moment = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except (AttributeError, TypeError, ValueError):
        return None
    return moment.replace(tzinfo=moment.tzinfo or timezone.utc).astimezone(timezone.utc)


def strip_jira_markup(text):
    """Drop Jira wiki markup but keep the readable text, including code block content."""
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    # Odd parts are code/noformat bodies: only their tags are removed.
    parts = re.split(r'\{(code|noformat)(?::[^}\n]*)?\}(.*?)\{\1\}', text, flags=re.S)
    cleaned = []
    for index in range(0, len(parts), 3):
        part = parts[index]
        part = re.sub(r'\{(?:code|noformat|quote|color|panel|anchor)(?::[^}\n]*)?\}', '', part)
        part = re.sub(r'\{\{(.+?)\}\}', r'\1', part)
        part = re.sub(r'!(?!\s)[^!\n|]+\.\w{2,5}(?:\|[^!\n]*)?!', '', part)
        part = re.sub(r'\[~[^\]\n]+\]', '', part)
        part = re.sub(r'\[([^\[\]|\n]+)\|[^\[\]\n]+\]', r'\1', part)
        part = re.sub(r'\[((?:https?|ftp|mailto):[^\[\]\s]+)\]', r'\1', part)
        part = re.sub(r'^[ \t]*(?:h[1-6]\.|bq\.|[*#]+|-)[ \t]+', '', part, flags=re.M)
        part = re.sub(r'^[ \t]*-{4,}[ \t]*$', '', part, flags=re.M)
        part = re.sub(r'^[ \t]*\|.*$', lambda row: ' '.join(row[0].replace('|', ' ').split()), part, flags=re.M)
        part = re.sub(r'(?<![\w*])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![\w*])', r'\1', part)
        part = re.sub(r'(?<![\w/])_(?=\S)([^_\n]+?)(?<=\S)_(?!\w)', r'\1', part)
        cleaned.append(part)
        if index + 2 < len(parts):
            cleaned.append(parts[index + 2])
    text = re.sub(r'[ \t]+\n', '\n', ''.join(cleaned))
    return re.sub(r'\n{3,}', '\n\n', text).strip()


def check_jira_fields(issues, fields):
    """Report how often each Jira field exists and has a value; warn when one is unusable."""
    totals, present, filled = Counter(), defaultdict(Counter), defaultdict(Counter)
    for issue in issues:
        repository = issue['repository']
        totals[repository] += 1
        for field in fields:
            present[repository][field] += field in issue['fields']
            filled[repository][field] += _filled(issue['fields'].get(field))
    if not totals:
        raise ValueError('No Jira issues to check')
    report = {'repositories': {}, 'warnings': []}
    for repository, total in totals.items():
        rows = {}
        for field in fields:
            exists, valued = present[repository][field], filled[repository][field]
            rows[field] = {'present': exists, 'with_value': valued, 'value_rate': round(valued / total, 4)}
            if not exists:
                report['warnings'].append(f'{repository}: field {field!r} is MISSING from every issue')
            elif not valued:
                report['warnings'].append(f'{repository}: field {field!r} exists but is always empty')
        report['repositories'][repository] = {'issues': total, 'fields': rows}
    for warning in report['warnings']:
        _warn(warning)
    return report


def _clusters(rows, link_types):
    """Join issues that share exact text or a duplicate link; map each source ID to a cluster root."""
    parent = {row['source_id']: row['source_id'] for row in rows}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def join(a, b):
        a, b = sorted((find(a), find(b)))
        parent[b] = a

    first = {}
    for row in rows:
        if row['content_hash']:
            join(row['source_id'], first.setdefault(row['content_hash'], row['source_id']))
        for link in row['fields'].get('issuelinks') or []:
            if str(_name(link.get('type'))).casefold() not in link_types:
                continue
            for side in ('inwardIssue', 'outwardIssue'):
                target = f"jira:{row['repository']}/{(link.get(side) or {}).get('key')}"
                if target in parent:
                    join(row['source_id'], target)
    return {key: find(key) for key in parent}


def split_cutoffs(moments, config):
    """Use the registry dates, or derive both from the issue timestamps."""
    dates = [config['dev_start'], config['test_start']]
    if any(dates) and not all(dates):
        raise ValueError('time_split needs both dev_start and test_start, or neither')
    if all(dates):
        dev, test = map(_created, dates)
        if dev is None or test is None:
            raise ValueError('time_split dates must be ISO 8601')
    else:
        fractions, ordered = config['default_fractions'], sorted(moments)
        if set(fractions) != set(SPLITS) or min(fractions.values()) <= 0 or abs(sum(fractions.values()) - 1) > 1e-9:
            raise ValueError('time_split default_fractions need positive train, dev and test values that sum to 1')
        if not ordered:
            raise ValueError('No issue has a usable created timestamp; a time split is impossible')
        dev = ordered[round(len(ordered) * fractions['train'])]
        test = ordered[min(round(len(ordered) * (fractions['train'] + fractions['dev'])), len(ordered) - 1)]
    if dev >= test:
        raise ValueError('time_split dev_start must be before test_start')
    return dev, test


def prepare_jira_t1(issues, registry):
    """Label issues by type and split them by time.

    A cluster belongs to the split of its latest issue. Members dated in an earlier split are
    dropped, never moved. One labelled issue is kept per identical text; conflicting labels are
    quarantined. Exact text and Duplicate links do not prove that semantic near-duplicates are absent.
    """
    config, source = registry['t1'], registry['public_jira']
    mapping, excluded = config['label_mapping'], set(config['excluded_issuetypes'])
    link_types = {name.casefold() for name in registry['t4']['positive_link_types']}
    stats, unmapped, rows, seen = Counter(), Counter(), [], set()
    for issue in issues:
        stats['raw'] += 1
        source_id = f"jira:{issue['repository']}/{issue['key']}"
        if source_id in seen:
            raise ValueError(f'Duplicate issue key: {source_id}')
        seen.add(source_id)
        fields = issue['fields']
        text = '\n\n'.join(filter(None, (strip_jira_markup(fields.get(name) or '')
                                         for name in config['text_fields'])))
        normalized = ' '.join(text.split()).casefold()
        rows.append({'repository': issue['repository'], 'key': issue['key'], 'source_id': source_id,
                     'fields': fields, 'text': text, 'created': _created(fields.get('created')),
                     'content_hash': hashlib.sha256(normalized.encode()).hexdigest() if normalized else None})
    if not any(_filled(row['fields'].get(config['label_field'])) for row in rows):
        raise ValueError(f"No issue has {config['label_field']!r}; T1 cannot be labelled from this dump")

    dev_start, test_start = split_cutoffs([r['created'] for r in rows if r['created']], source['time_split'])
    roots = _clusters(rows, link_types)
    latest = {}
    for row in rows:
        moment = row['created']
        row['split'] = (None if moment is None else 'train' if moment < dev_start else
                        'dev' if moment < test_start else 'test')
        if moment:
            root = roots[row['source_id']]
            latest[root] = max(latest.get(root, 'train'), row['split'], key=SPLITS.index)

    labels, candidates = defaultdict(set), []
    for row in rows:
        issuetype = _name(row['fields'].get(config['label_field']))
        if issuetype in excluded:
            stats['excluded_issuetype'] += 1
        elif issuetype not in mapping:
            stats['unmapped_issuetype'] += 1
            unmapped[str(issuetype)] += 1
        elif not row['text']:
            stats['empty_text'] += 1
        elif row['split'] is None:
            stats['missing_created'] += 1
        else:
            row['issuetype'], row['label'] = issuetype, mapping[issuetype]
            labels[row['content_hash']].add(row['label'])
            candidates.append(row)

    prepared, kept = {split: [] for split in SPLITS}, {}
    discarded, conflicts = [], []
    for row in sorted(candidates, key=lambda item: (item['created'], item['source_id'])):
        root = roots[row['source_id']]
        record = {'id': row['source_id'], 'text': row['text'], 'label': row['label'],
                  'split': row['split'], 'cluster_id': 'jira-cluster:' + root,
                  'source_ids': [row['source_id']], 'source_issuetype': row['issuetype'],
                  'repository': row['repository'], 'issue_key': row['key'],
                  'created_at': row['created'].isoformat(), 'content_hash': row['content_hash'],
                  'source_dataset': source['doi']}
        reason = ('cluster_in_later_split' if row['split'] != latest[root] else
                  'duplicate_text' if row['content_hash'] in kept else None)
        if len(labels[row['content_hash']]) > 1:
            conflicts.append(dict(record, quarantine_reason='conflicting_target_labels'))
        elif reason:
            discarded.append({'id': record['id'], 'split': row['split'], 'cluster_id': record['cluster_id'],
                              'reason': reason, 'cluster_split': latest[root]})
            stats[reason] += 1
        else:
            kept[row['content_hash']] = record['id']
            prepared[row['split']].append(record)
    stats['conflicting_labels'] = len(conflicts)
    if unmapped:
        _warn(f'issue types without a T1 label were excluded: {dict(unmapped.most_common())}')
    cutoffs = {'dev_start': dev_start.isoformat(), 'test_start': test_start.isoformat()}
    clusters = [{'source_id': row['source_id'], 'cluster_id': 'jira-cluster:' + roots[row['source_id']],
                 'cluster_split': latest.get(roots[row['source_id']])} for row in rows]
    report = {'stats': dict(stats), 'unmapped_issuetypes': dict(unmapped), 'cutoffs': cutoffs,
              'labels': {split: dict(Counter(r['label'] for r in prepared[split])) for split in SPLITS},
              'discarded': discarded, 'conflicts': conflicts, 'clusters': clusters,
              'near_duplicate_clusters_verified': False}
    return prepared, report


def _download(source, raw_dir):
    """Fetch the pinned Zenodo file; reuse it only after its checksum matches."""
    import httpx

    expected = source['archive']
    algorithm, checksum = expected['checksum'].split(':', 1)

    def digest(path):
        value = hashlib.new(algorithm)
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b''):
                value.update(chunk)
        return value.hexdigest()

    target = raw_dir / expected['filename']
    if target.is_file():
        if digest(target) != checksum:
            raise ValueError(f'Checksum mismatch: {target}; inspect the file before retrying')
        return target
    response = httpx.get(source['metadata_url'], timeout=60, follow_redirects=True)
    response.raise_for_status()
    record = response.json()
    entry = next((f for f in record.get('files', []) if f.get('key') == expected['filename']), None)
    if str(record.get('id')) != str(source['record_id']) or not entry or entry['checksum'] != expected['checksum']:
        raise ValueError('Zenodo record differs from the registry; inspect it before downloading')
    raw_dir.mkdir(parents=True, exist_ok=True)
    _write_json(raw_dir / 'zenodo-record.json', record)
    partial = target.with_name(target.name + '.part')
    with httpx.stream('GET', entry['links']['self'], timeout=120, follow_redirects=True) as response:
        response.raise_for_status()
        with partial.open('wb') as stream:
            for chunk in response.iter_bytes(1 << 20):
                stream.write(chunk)
    if digest(partial) != checksum:
        raise ValueError(f'Checksum mismatch after download: {partial}')
    partial.replace(target)
    return target


def _export(repository, uri, *options):
    """Stream one restored collection as JSON documents."""
    import subprocess

    command = ['mongoexport', '--quiet', f'--uri={uri}', f'--db={RESTORE_DB}',
               f'--collection={repository}', *options]
    with subprocess.Popen(command, stdout=subprocess.PIPE, encoding='utf-8') as process:
        for line in process.stdout:
            if line.strip():
                yield json.loads(line)
    if process.returncode:
        raise ValueError(f'mongoexport failed for {repository} (exit {process.returncode})')


def _restore(archive, source, uri):
    """Restore only the selected repositories into a dedicated database, never over existing data."""
    import shutil
    import subprocess
    import zipfile

    repositories = source['repositories']
    for repository in repositories:
        if list(_export(repository, uri, '--limit=1')):
            raise ValueError(f'{RESTORE_DB}.{repository} already has data but no completed restore is recorded; '
                             'inspect or drop that database before retrying')
    with zipfile.ZipFile(archive) as bundle:
        names = [info.filename for info in bundle.infolist() if not info.is_dir()]
        members = [source['dump_member']] if source['dump_member'] else [
            name for name in names if name.casefold().endswith(('.archive', '.archive.gz'))]
        if len(members) != 1 or members[0] not in names:
            raise ValueError(f'Expected one mongodump archive, found {members}; set public_jira.dump_member. '
                             f'Files in the zip: {names[:50]}')
        with bundle.open(members[0]) as stream:
            compressed = stream.peek(2)[:2] == b'\x1f\x8b'
            command = ['mongorestore', f'--uri={uri}', '--archive', '--nsFrom=$db$.$collection$',
                       f'--nsTo={RESTORE_DB}.$collection$',
                       *(f'--nsInclude=*.{repository}' for repository in repositories)]
            if compressed:
                command.append('--gzip')
            with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
                try:
                    shutil.copyfileobj(stream, process.stdin, 1 << 20)
                    process.stdin.close()
                except OSError:
                    pass  # The exit code below reports the failure.
    if process.returncode:
        raise ValueError(f'mongorestore failed (exit {process.returncode}); see its output above')
    return members[0]


def _select(document, repository):
    """Keep the issue key and the needed fields; absent fields stay absent."""
    fields = document.get('fields')
    if not document.get('key') or not isinstance(fields, dict):
        raise ValueError(f'{repository}: unexpected issue structure, top-level keys {sorted(document)}')
    return {'repository': repository, 'key': document['key'],
            'fields': {name: fields[name] for name in EXPORT_FIELDS if name in fields}}


def _dump_rows(path, rows):
    count = 0
    partial = path.with_name(path.name + '.part')
    with partial.open('w', encoding='utf-8', newline='\n') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            count += 1
    partial.replace(path)
    return count


def read_jira_issues(registry=None):
    """Yield the locally exported issues of every selected repository."""
    source = (registry or _registry())['public_jira']
    for repository in source['repositories']:
        path = Path(source['raw_output_dir']) / f'{repository}.jsonl'
        if not path.is_file():
            raise ValueError(f'Missing local Jira export: {path}; run import --download first')
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                yield json.loads(line)


def report_jira_fields():
    """Run check_jira_fields on the local export and save the report."""
    registry = _registry()
    report = check_jira_fields(read_jira_issues(registry), registry['public_jira']['checked_fields'])
    _write_json(Path(registry['public_jira']['raw_output_dir']) / 'field_report.json', report)
    return report


def import_public_jira(*, download=False):
    """Export the selected repositories, then prepare T1; network and MongoDB need explicit opt-in."""
    import os

    registry = _registry()
    source = registry['public_jira']
    raw_dir, output = Path(source['raw_output_dir']), Path(source['prepared_output_dir'])
    export_path, manifest_path = raw_dir / 'export.manifest.json', output / 'manifest.json'
    identity = {'doi': source['doi'], 'checksum': source['archive']['checksum'],
                'repositories': source['repositories']}
    settings = {'t1': registry['t1'], 'time_split': source['time_split'],
                'duplicate_link_types': registry['t4']['positive_link_types']}
    if export_path.is_file():
        if download:
            raise ValueError('Jira data already exists; omit --download to reuse it')
        exported = json.loads(export_path.read_text(encoding='utf-8'))
        if {key: exported[key] for key in identity} != identity:
            raise ValueError('Local Jira export differs from registry; inspect before reimporting')
    elif not download:
        raise ValueError('No local Jira export; use import --download to download explicitly')
    else:
        uri = os.environ.get('MONGODB_URI', 'mongodb://localhost:27017')
        archive = _download(source, raw_dir)
        restore_path = raw_dir / 'restore.manifest.json'
        if not restore_path.is_file():
            _write_json(restore_path, dict(identity, dump_member=_restore(archive, source, uri)))
        elif {k: v for k, v in json.loads(restore_path.read_text(encoding='utf-8')).items()
              if k in identity} != identity:
            raise ValueError(f'{restore_path} differs from registry; inspect before reimporting')
        counts = {}
        for repository in source['repositories']:
            counts[repository] = _dump_rows(raw_dir / f'{repository}.jsonl', (
                _select(document, repository) for document in _export(repository, uri)))
            if not counts[repository]:
                raise ValueError(f'No issues exported for {repository}; check the collection names in the '
                                 'mongorestore output against public_jira.repositories')
        _write_json(export_path, dict(identity, issues=counts))

    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest['source'] != identity or manifest['settings'] != settings:
            raise ValueError(f'{output} was prepared with other settings; move it away to rebuild T1')
        return manifest
    fields = report_jira_fields()
    prepared, report = prepare_jira_t1(read_jira_issues(registry), registry)
    output.mkdir(parents=True, exist_ok=True)
    for split, rows in prepared.items():
        _dump_rows(output / f't1.{split}.jsonl', rows)
    for name, key in [('deduplication', 'discarded'), ('conflicting_labels', 'conflicts'),
                      ('issue_clusters', 'clusters')]:
        _dump_rows(output / f'{name}.jsonl', report[key])
    _write_json(output / 'split_cutoffs.json', report['cutoffs'])
    manifest = {'source': identity, 'settings': settings, 'field_report': fields,
                **{key: report[key] for key in ('stats', 'unmapped_issuetypes', 'cutoffs', 'labels',
                                                'near_duplicate_clusters_verified')}}
    _write_json(manifest_path, manifest)
    return manifest


def jira_t1_rows(benchmark):
    """T1 train/dev rows; test-period issues and benchmark sources never become training labels."""
    from .research import read_jsonl

    output = Path(_registry()['public_jira']['prepared_output_dir'])
    reserved_ids = {r['id'] for r in benchmark}
    reserved_clusters = {r['cluster_id'] for r in benchmark}
    reserved_sources = {key for r in benchmark for key in r['source_ids']}
    return [dict(row, split=split) for split in ('train', 'dev')
            for row in read_jsonl(output / f't1.{split}.jsonl')
            if not (row['id'] in reserved_ids or row['cluster_id'] in reserved_clusters or
                    reserved_sources.intersection(row['source_ids']))]


def prepare_splits():
    """Validate every task before writing any output; never generate missing labels."""
    from .research import assert_no_leakage, dataset_digest, read_jsonl, write_jsonl
    from .schemas import BugRecord, Email, State
    from .tasks import clean_email, evidence_verify

    required = {task: Path(f'data/raw/{task}.jsonl') for task in ['t2', 't3', 't4', 'benchmark']}
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise ValueError(
            'Full pipeline preparation requires reviewed inputs:\n- ' + '\n- '.join(missing) +
            '\nT1 can use the local Public Jira export when data/raw/t1.jsonl is absent. '
            'Jira issue types do not supply T2/T3 annotations, T4 pairs or benchmark labels. '
            'Prepare these inputs before retrying; no splits were written.'
        )
    tasks = {task: read_jsonl(path) for task, path in required.items()}
    t1_path = Path('data/raw/t1.jsonl')
    tasks['t1'] = read_jsonl(t1_path) if t1_path.exists() else jira_t1_rows(tasks['benchmark'])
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
