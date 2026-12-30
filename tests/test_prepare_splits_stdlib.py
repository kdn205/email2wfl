"""Regression checks for notebook/CLI split preparation; local test inputs only."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from email_agent.data_prep import jira_t1_rows, prepare_splits


@contextmanager
def local_workspace():
    previous = Path.cwd()
    with tempfile.TemporaryDirectory() as directory:
        os.chdir(directory)
        try:
            yield Path(directory)
        finally:
            os.chdir(previous)


class PrepareSplitsTests(unittest.TestCase):
    def test_missing_inputs_report_all_paths_without_writing(self):
        with local_workspace(), patch('email_agent.research.write_jsonl') as write:
            with self.assertRaises(ValueError) as error:
                prepare_splits()
            for task in ('t2', 't3', 't4', 'benchmark'):
                self.assertIn(f'data/raw/{task}.jsonl', str(error.exception))
            self.assertIn('T1 can use the local Public Jira export', str(error.exception))
            write.assert_not_called()
            self.assertFalse(Path('data/splits').exists())

    def test_jira_fallback_excludes_reserved_rows_and_never_reads_source_test(self):
        with local_workspace():
            Path('configs').mkdir()
            Path('configs/datasets.v1.json').write_text(json.dumps({'public_jira': {'prepared_output_dir': 'jira'}}))
            Path('jira').mkdir()
            rows = [dict(id=f'row-{i}', cluster_id=f'cluster-{i}', source_ids=[f'source-{i}'],
                         text=f'test-only email {i}', label='BUG_REPORT') for i in range(4)]
            Path('jira/t1.train.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
            validation = dict(id='validation', cluster_id='validation', source_ids=['validation'],
                              text='test-only validation email', label='NOT_BUG_REPORT')
            Path('jira/t1.dev.jsonl').write_text(json.dumps(validation))
            Path('jira/t1.test.jsonl').write_text('must never be read')
            reserved = [dict(id='row-0', cluster_id='cluster-1', source_ids=['source-2'])]
            selected = jira_t1_rows(reserved)
            self.assertEqual([(r['id'], r['split']) for r in selected],
                             [('row-3', 'train'), ('validation', 'dev')])
            self.assertFalse(Path('data/raw/t1.jsonl').exists())

    def test_pipeline_uses_jira_without_requiring_raw_t1(self):
        with local_workspace():
            Path('data/raw').mkdir(parents=True)
            for task in ('t2', 't3', 't4', 'benchmark'):
                Path(f'data/raw/{task}.jsonl').write_text('{}')
            with patch('email_agent.data_prep.jira_t1_rows', side_effect=ValueError('fallback reached')) as fallback:
                with self.assertRaisesRegex(ValueError, 'fallback reached'):
                    prepare_splits()
                fallback.assert_called_once_with([{}])
            self.assertFalse(Path('data/splits').exists())


if __name__ == '__main__':
    unittest.main()
