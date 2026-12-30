"""Public Jira preparation on made-up issues; no download, MongoDB or real data."""
import contextlib
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import zipfile

from email_agent import data_prep
from email_agent.data_prep import (check_jira_fields, import_public_jira, jira_t1_rows, prepare_jira_t1,
                                   strip_jira_markup)
from email_agent.research import read_jsonl
from test_prepare_splits_stdlib import local_workspace

REGISTRY = json.loads((Path(__file__).resolve().parents[1] / 'configs/datasets.v1.json').read_text(encoding='utf-8'))
TRAIN, DEV, TEST = '2020-01-01', '2021-06-01', '2022-06-01'


def registry():
    value = json.loads(json.dumps(REGISTRY))
    value['public_jira']['time_split'].update(dev_start='2021-01-01', test_start='2022-01-01')
    return value


def issue(key, summary, *, kind='Bug', day=TRAIN, repository='Qt', links=(), **fields):
    return {'repository': repository, 'key': key, 'fields': {
        'summary': summary, 'issuetype': {'name': kind}, 'created': f'{day}T00:00:00.000+0000',
        'issuelinks': [{'type': {'name': name}, 'outwardIssue': {'key': target}} for name, target in links],
        **fields}}


class JiraT1Tests(unittest.TestCase):
    def prepare(self, issues, config=None):
        with contextlib.redirect_stderr(io.StringIO()) as self.stderr:
            return prepare_jira_t1(issues, config or registry())

    def test_issue_types_map_to_labels_and_unknown_types_are_excluded(self):
        kinds = ['Bug', 'Improvement', 'New Feature', 'Task', 'Wish', 'Question', 'Documentation',
                 'Epic', 'Sub-task', 'Suggestion']
        rows, report = self.prepare([issue(f'Q-{i}', f'Text {i}', kind=kind) for i, kind in enumerate(kinds)])
        labels = {row['source_issuetype']: row['label'] for row in rows['train']}
        self.assertEqual(labels, {'Bug': 'BUG_REPORT', **dict.fromkeys(kinds[1:7], 'NOT_BUG_REPORT')})
        self.assertEqual(report['stats']['excluded_issuetype'], 2)
        self.assertEqual(report['unmapped_issuetypes'], {'Suggestion': 1})
        self.assertIn('Suggestion', self.stderr.getvalue())

    def test_time_split_boundaries_and_provenance(self):
        rows, report = self.prepare([issue('Q-1', 'a', day='2020-12-31'), issue('Q-2', 'b', day='2021-01-01'),
                                     issue('Q-3', 'c', day='2021-12-31'), issue('Q-4', 'd', day='2022-01-01')])
        self.assertEqual({s: [r['issue_key'] for r in rows[s]] for s in rows},
                         {'train': ['Q-1'], 'dev': ['Q-2', 'Q-3'], 'test': ['Q-4']})
        self.assertEqual(rows['train'][0]['source_ids'], ['jira:Qt/Q-1'])
        self.assertEqual(rows['train'][0]['cluster_id'], 'jira-cluster:jira:Qt/Q-1')
        self.assertTrue(report['cutoffs']['dev_start'].startswith('2021-01-01'))

    def test_null_dates_are_derived_from_fractions(self):
        rows, _ = self.prepare([issue(f'Q-{i}', f'Text {i}', day=f'2020-01-{i + 1:02d}') for i in range(20)], REGISTRY)
        self.assertEqual([len(rows[split]) for split in ('train', 'dev', 'test')], [14, 3, 3])

    def test_fractions_must_sum_to_one(self):
        config = json.loads(json.dumps(REGISTRY))
        config['public_jira']['time_split']['default_fractions'] = {'train': 0.75, 'dev': 0.15, 'test': 0.15}
        with self.assertRaisesRegex(ValueError, 'sum to 1'):
            self.prepare([issue('Q-1', 'a'), issue('Q-2', 'b', day=TEST)], config)

    def test_duplicate_text_keeps_one_issue_in_the_latest_split(self):
        rows, report = self.prepare([issue('Q-1', ' Same  text '), issue('Q-2', 'same text', day=TEST),
                                     issue('Q-3', 'Twice'), issue('Q-4', 'twice')])
        self.assertEqual([r['issue_key'] for r in rows['test']], ['Q-2'])
        self.assertEqual([r['issue_key'] for r in rows['train']], ['Q-3'])
        self.assertEqual({d['id']: d['reason'] for d in report['discarded']},
                         {'jira:Qt/Q-1': 'cluster_in_later_split', 'jira:Qt/Q-4': 'duplicate_text'})

    def test_duplicate_links_join_clusters_but_relates_does_not(self):
        rows, _ = self.prepare([issue('Q-1', 'old'), issue('Q-2', 'new', day=DEV, links=[('Duplicate', 'Q-1')]),
                                issue('Q-3', 'other'), issue('Q-4', 'later', day=DEV, links=[('Relates', 'Q-3')]),
                                issue('Q-1', 'same key elsewhere', repository='Spring')])
        self.assertEqual([r['id'] for r in rows['train']], ['jira:Qt/Q-3', 'jira:Spring/Q-1'])
        self.assertEqual([r['issue_key'] for r in rows['dev']], ['Q-2', 'Q-4'])

    def test_conflicting_labels_are_quarantined(self):
        rows, report = self.prepare([issue('Q-1', 'Same'), issue('Q-2', 'same', kind='Task')])
        self.assertEqual(rows['train'], [])
        self.assertEqual(len(report['conflicts']), 2)

    def test_unusable_issues_are_counted_and_missing_types_fail(self):
        no_date = issue('Q-2', 'no date')
        del no_date['fields']['created']
        rows, report = self.prepare([issue('Q-1', ' '), no_date, issue('Q-3', 'ok')])
        self.assertEqual([r['issue_key'] for r in rows['train']], ['Q-3'])
        self.assertEqual((report['stats']['empty_text'], report['stats']['missing_created']), (1, 1))
        untyped = issue('Q-1', 'x')
        del untyped['fields']['issuetype']
        with self.assertRaisesRegex(ValueError, 'issuetype'):
            self.prepare([untyped])

    def test_markup_is_removed_and_text_kept(self):
        source = ('h2. Steps\r\n# Open *File* menu\r\n* see [docs|https://x.test/a_b_c]\n{color:red}red{color} '
                  '{{my_var_name}} !shot.png|thumbnail!\n{code:cpp}\nint *a, *b;\n{code}\n||A||B||\n|1|2|\n'
                  'snake_case_name 2*3*4 [~someone]')
        self.assertEqual(strip_jira_markup(source),
                         'Steps\nOpen File menu\nsee docs\nred my_var_name\n\nint *a, *b;\n\nA B\n1 2\n'
                         'snake_case_name 2*3*4')


class JiraFieldCheckTests(unittest.TestCase):
    def test_reports_rates_and_warns_about_missing_and_empty_fields(self):
        rows = [issue('Q-1', 'a', environment='Linux', versions=[], priority={'name': 'P1'}),
                issue('Q-2', 'b', environment=' ', versions=[], priority=None)]
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            report = check_jira_fields(rows, ['environment', 'versions', 'priority', 'resolution'])
        fields = report['repositories']['Qt']['fields']
        self.assertEqual(fields['environment'], {'present': 2, 'with_value': 1, 'value_rate': 0.5})
        self.assertEqual(fields['priority']['with_value'], 1)
        self.assertIn("'resolution' is MISSING", stderr.getvalue())
        self.assertIn("'versions' exists but is always empty", stderr.getvalue())
        self.assertEqual(len(report['warnings']), 2)


class JiraImportTests(unittest.TestCase):
    def test_local_export_is_prepared_without_download_and_reused(self):
        with local_workspace(), contextlib.redirect_stderr(io.StringIO()):
            config = registry()
            config['public_jira']['repositories'] = ['Qt']
            Path('configs').mkdir()
            Path('configs/datasets.v1.json').write_text(json.dumps(config), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'No local Jira export'):
                import_public_jira()
            raw = Path(config['public_jira']['raw_output_dir'])
            raw.mkdir(parents=True)
            issues = [issue('Q-1', 'line\u2028separator'), issue('Q-2', 'dev row', day=DEV),
                      issue('Q-3', 'test row', day=TEST)]
            (raw / 'Qt.jsonl').write_text(''.join(json.dumps(i, ensure_ascii=False) + '\n' for i in issues),
                                          encoding='utf-8')
            (raw / 'export.manifest.json').write_text(json.dumps({
                'doi': config['public_jira']['doi'], 'checksum': config['public_jira']['archive']['checksum'],
                'repositories': ['Qt'], 'issues': {'Qt': 3}}), encoding='utf-8')
            with patch.object(data_prep, '_download', side_effect=AssertionError('network')):
                manifest = import_public_jira()
                self.assertEqual(import_public_jira(), manifest)
                with self.assertRaisesRegex(ValueError, 'already exists'):
                    import_public_jira(download=True)
            output = Path(config['public_jira']['prepared_output_dir'])
            self.assertEqual(read_jsonl(output / 't1.train.jsonl')[0]['text'], 'line\u2028separator')
            self.assertEqual([(r['issue_key'], r['split']) for r in jira_t1_rows([])],
                             [('Q-1', 'train'), ('Q-2', 'dev')])
            config['t1']['label_mapping']['Epic'] = 'NOT_BUG_REPORT'
            Path('configs/datasets.v1.json').write_text(json.dumps(config), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'other settings'):
                import_public_jira()

    def test_unexpected_dump_layout_and_issue_structure_fail_clearly(self):
        with local_workspace(), patch.object(data_prep, '_export', return_value=iter(())):
            with zipfile.ZipFile('dump.zip', 'w') as bundle:
                bundle.writestr('README.txt', 'no dump here')
            with self.assertRaisesRegex(ValueError, 'README.txt'):
                data_prep._restore('dump.zip', REGISTRY['public_jira'], 'mongodb://unused')
        with self.assertRaisesRegex(ValueError, 'unexpected issue structure'):
            data_prep._select({'id': '1', 'summary': 'flat'}, 'Qt')


if __name__ == '__main__':
    unittest.main()
