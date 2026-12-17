"""Offline training contracts; no model, dataset download or artifact writes."""
import json
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from pydantic import ValidationError

from email_agent.schemas import blank_bug
from email_agent.training import (TaskOptions, completion_tokens, load_options, require_new_outputs,
                                  task_data, train_t4, training_run)
from test_support import make_emails
from test_prepare_splits_stdlib import local_workspace


class CharacterProcessor:
    """Minimal tokenizer/template stand-in to inspect supervised token boundaries."""
    @property
    def tokenizer(self):
        return self

    def __call__(self, text, **kwargs):
        return {'input_ids': [ord(c) for c in text], 'attention_mask': [1] * len(text)}

    def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
        text = ''.join(f"<{m['role']}>{m['content']}" for m in messages)
        return text + ('<assistant>' if add_generation_prompt else '<eos>')


class TrainingTests(unittest.TestCase):
    def row(self):
        return {'id': 'test-only', 'email': make_emails()[0].model_dump(), 'bug_record': blank_bug().model_dump()}

    def test_completion_masks_prompt_but_preserves_entire_json_and_eos(self):
        row, processor = self.row(), CharacterProcessor()
        tokens = completion_tokens(row, processor, 'INSTRUCTIONS', 20000)
        labels = tokens['labels']
        boundary = next(i for i, label in enumerate(labels) if label != -100)
        prefix = ''.join(chr(i) for i in tokens['input_ids'][:boundary])
        answer = ''.join(chr(i) for i in labels[boundary:])
        self.assertIn('INSTRUCTIONS', prefix)
        self.assertIn('UNTRUSTED_DATA', prefix)
        self.assertTrue(answer.endswith('<eos>'))
        self.assertEqual(json.loads(answer[:-5]), row['bug_record'])
        self.assertEqual(len(tokens['input_ids']), len(labels))
        self.assertTrue(all(label == -100 for label in labels[:boundary]))

    def test_overlength_target_is_rejected_instead_of_truncated(self):
        with self.assertRaisesRegex(ValueError, 'instead of truncating JSON'):
            completion_tokens(self.row(), CharacterProcessor(), 'system', 10)

    def test_unstable_template_boundary_is_rejected(self):
        processor = CharacterProcessor()
        original = processor.apply_chat_template

        def inconsistent(messages, **kwargs):
            return ('different' if kwargs['add_generation_prompt'] else '') + original(messages, **kwargs)

        with patch.object(processor, 'apply_chat_template', side_effect=inconsistent):
            with self.assertRaisesRegex(ValueError, 'completion boundary'):
                completion_tokens(self.row(), processor, 'system', 20000)

    def test_unsupported_target_evidence_is_rejected(self):
        row = self.row()
        row['bug_record']['environment'] = {'value': 'Linux', 'quote': 'invented quote', 'status': 'STATED'}
        with self.assertRaisesRegex(ValueError, 'unsupported evidence'):
            completion_tokens(row, CharacterProcessor(), 'system', 20000)

    def test_config_rejects_typos_and_invalid_training_values(self):
        for overrides in [{'batch_size': 0}, {'learning_rate': -1}, {'batch_szie': 4}]:
            with self.subTest(overrides=overrides), self.assertRaises(ValidationError):
                TaskOptions.model_validate(dict(model_id='local-test-only', epochs=1, batch_size=1, output_path='test-only-output') | overrides)
        for task in ('t1', 't2', 't3', 't4'):
            self.assertGreater(load_options(task).max_length, 0)

    def test_runs_are_distinct_and_retain_failure_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            options = load_options('t1')
            rows = [{'id': 'test-only'}]
            with training_run('t1', options, rows, rows, root=directory) as (first, manifest):
                manifest['best_metric'] = .75
            with self.assertRaises(RuntimeError):
                with training_run('t1', options, rows, rows, root=directory) as (second, _):
                    raise RuntimeError('sensitive detail must not enter manifest')
            self.assertNotEqual(first, second)
            completed = json.loads((first / 'manifest.json').read_text())
            failed = json.loads((second / 'manifest.json').read_text())
            self.assertEqual(completed['status'], 'COMPLETED')
            self.assertEqual(completed['best_metric'], .75)
            self.assertEqual(failed['status'], 'FAILED')
            self.assertEqual(failed['error_type'], 'RuntimeError')
            self.assertNotIn('sensitive detail', json.dumps(failed))
            self.assertEqual(completed['train']['rows'], 1)
            self.assertEqual(len(completed['train']['sha256']), 64)

    def test_existing_artifact_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / 'weights'
            artifact.write_bytes(b'existing-weights')
            with self.assertRaisesRegex(ValueError, 'already exists'):
                require_new_outputs(artifact)
            self.assertEqual(artifact.read_bytes(), b'existing-weights')

    def write_raw(self, rows):
        Path('data/raw').mkdir(parents=True, exist_ok=True)
        Path('data/raw/t4.jsonl').write_text('\n'.join(json.dumps(row) for row in rows))

    def pair_rows(self):
        return [dict(id=split, cluster_id=split, source_ids=[split], split=split,
                     query='test-only bug query', passage='test-only issue passage', label=1)
                for split in ('train', 'dev')]

    def test_empty_data_blocks_training(self):
        with local_workspace():
            self.write_raw(self.pair_rows()[:1])
            with self.assertRaisesRegex(ValueError, 'train and dev'):
                task_data('t4')

    def test_training_rechecks_split_membership_and_source_leakage(self):
        with local_workspace():
            rows = self.pair_rows()
            rows[1]['source_ids'] = rows[0]['source_ids']
            self.write_raw(rows)
            with self.assertRaisesRegex(ValueError, 'Leakage'):
                task_data('t4')
            rows[1].update(source_ids=['dev'], split='test')
            self.write_raw(rows)
            with self.assertRaisesRegex(ValueError, 'train/dev only'):
                task_data('t4')

    def test_t4_uses_only_its_config_and_reviewed_raw_data(self):
        with local_workspace():
            config = {'version': 'test-only', 'seed': 7, 'reranker_model': 'output/reranker',
                      'training': {'t3': 'invalid unused settings',
                                   't4': {'epochs': 1, 'batch_size': 2}}}
            path = Path('config.json')
            path.write_text(json.dumps(config))
            options = load_options('t4', path)
            self.assertEqual(options.model_id, 'cross-encoder/ms-marco-MiniLM-L-6-v2')
            self.assertEqual(options.output_path, 'output/reranker')
            self.assertEqual(options.seed, 7)
            self.write_raw(self.pair_rows())
            train, dev = task_data('t4')
            self.assertEqual([r['split'] for r in train + dev], ['train', 'dev'])
            self.assertFalse(Path('data/splits').exists())

    def test_t4_entry_point_and_cli_preflight_need_no_t3_or_corpus(self):
        # Fake only the external trainer; exercise the real task/config/data/run wiring.
        spec = importlib.util.spec_from_file_location('training_cli_test', 'scripts/train.py')
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        model = SimpleNamespace(config=SimpleNamespace(_commit_hash='test-only'), save_pretrained=Mock())
        trainer = SimpleNamespace(model=model, train=Mock(), state=SimpleNamespace(
            best_model_checkpoint='test-checkpoint', best_metric=.1, global_step=1, log_history=[]))
        modules = {name: ModuleType(name) for name in ('datasets', 'transformers', 'sentence_transformers',
                   'sentence_transformers.cross_encoder', 'sentence_transformers.cross_encoder.losses')}
        modules['datasets'].Dataset = SimpleNamespace(from_dict=lambda data: data)
        modules['transformers'].set_seed = Mock()
        modules['sentence_transformers'].CrossEncoder = Mock(return_value=model)
        cross_encoder = modules['sentence_transformers.cross_encoder']
        cross_encoder.CrossEncoderTrainer = Mock(return_value=trainer)
        cross_encoder.CrossEncoderTrainingArguments = lambda **kwargs: kwargs
        modules['sentence_transformers.cross_encoder.losses'].BinaryCrossEntropyLoss = lambda model: object()
        with local_workspace():
            Path('configs').mkdir()
            Path('configs/pipeline.v1.json').write_text(json.dumps({
                'version': 'test-only', 'seed': 1, 'reranker_model': 'test-output',
                'training': {'t4': {'epochs': 1, 'batch_size': 1}}}))
            self.write_raw(self.pair_rows())
            settings = SimpleNamespace(config_path='configs/pipeline.v1.json')
            with patch('email_agent.training.Settings', return_value=settings), \
                 patch.object(cli, 'Settings', return_value=settings), \
                 patch.object(cli.importlib.util, 'find_spec', return_value=object()):
                self.assertEqual(cli.prerequisites(('t4',)), [])
            with patch('email_agent.training.Settings', return_value=settings), patch.dict(sys.modules, modules):
                result = train_t4()
            trainer.train.assert_called_once()
            model.save_pretrained.assert_called_once_with('test-output')
            self.assertEqual(result['best_dev_loss'], .1)
            self.assertFalse(Path('data/splits/benchmark').exists())
            self.assertFalse(Path('.runtime').exists())

    def test_partial_prepared_split_cannot_silently_fall_back_to_raw(self):
        with local_workspace():
            self.write_raw(self.pair_rows())
            Path('data/splits/t4').mkdir(parents=True)
            Path('data/splits/t4/train.jsonl').write_text(json.dumps(self.pair_rows()[0]))
            with self.assertRaisesRegex(ValueError, 'partial split'):
                task_data('t4')

    def test_t4_rejects_overlap_with_benchmark_even_in_dev(self):
        with local_workspace():
            rows = self.pair_rows()
            self.write_raw(rows)
            benchmark = dict(rows[1], id='benchmark-row')
            Path('data/raw/benchmark.jsonl').write_text(json.dumps(benchmark))
            with self.assertRaisesRegex(ValueError, 'Leakage'):
                task_data('t4')

    def test_benchmark_check_never_adds_benchmark_rows_to_training(self):
        with local_workspace():
            self.write_raw(self.pair_rows())
            Path('data/raw/benchmark.jsonl').write_text(json.dumps(
                dict(id='benchmark', cluster_id='benchmark', source_ids=['benchmark'], split='dev')))
            train, dev = task_data('t4')
            self.assertEqual(len(train), 1)
            self.assertEqual(len(dev), 1)
            self.assertEqual(dev[0]['id'], 'dev')

    def test_model_config_stays_with_prd_main_models(self):
        config = json.loads(Path('configs/pipeline.v1.json').read_text())
        self.assertEqual(load_options('t1').model_id, 'distilbert/distilbert-base-uncased')
        self.assertEqual(load_options('t2').model_id, 'Qwen/Qwen3.5-4B')
        config['training']['t2']['model_id'] = 'unreviewed-replacement'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'PRD main model'):
                load_options('t2', path)

    def test_optional_dev_evaluation_never_requests_final_holdout(self):
        from email_agent import evaluation

        for task, handler, dataset in [('t2', 'evaluate_extraction', 't2'),
                                       ('t3', 'evaluate_completeness', 'benchmark'),
                                       ('t4', 'evaluate_duplicates', 'benchmark')]:
            with self.subTest(task=task), patch.object(evaluation, handler, return_value={'test-only': 1}), \
                 patch.object(evaluation, 'load_task', return_value=[]) as load, \
                 patch.object(evaluation, 'save_report'):
                self.assertEqual(evaluation.evaluate_dev(task), {'test-only': 1})
                load.assert_called_once_with(dataset)

    def test_training_import_does_not_load_ml_libraries(self):
        result = subprocess.run([sys.executable, '-c',
            'import sys; from email_agent import training; '
            'assert callable(training.train_t2); '
            'assert not ({"torch", "transformers", "datasets", "peft", "setfit"} & sys.modules.keys())'],
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
