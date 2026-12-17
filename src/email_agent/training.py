"""Shared training for T1–T4, configuration and run provenance; ML imports stay lazy."""
import json
import os
import platform
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from .config import Settings
from .research import assert_no_leakage, classification_report, dataset_digest, read_jsonl, save_report
from .schemas import BugRecord, Email, State
from .tasks import clean_email, evidence_verify

__all__ = ["setup", "train_t1", "train_t2", "train_t3", "train_t4", "merge_t2"]

PRD_MODELS = {
    "t1": "distilbert/distilbert-base-uncased",
    "t2": "Qwen/Qwen3.5-4B",
    "t3": "sentence-transformers/all-MiniLM-L6-v2",
    "t4": "cross-encoder/ms-marco-MiniLM-L-6-v2",
}


class TaskOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str
    revision: str = "main"
    epochs: float = Field(gt=0)
    batch_size: int = Field(gt=0)
    eval_batch_size: int = Field(default=16, gt=0)
    learning_rate: float = Field(default=2e-5, gt=0)
    max_length: int = Field(default=512, gt=0)
    gradient_accumulation_steps: int = Field(default=1, gt=0)
    seed: int = 42
    output_path: str = Field(min_length=1)
    config_path: str = "configs/pipeline.v1.json"
    config_version: str = "unspecified"


class IntentOptions(TaskOptions):
    baseline_path: str = Field(min_length=1)


class SFTOptions(TaskOptions):
    adapter_path: str = "artifacts/t2/adapter"
    merged_path: str = "artifacts/t2/merged"
    lora_rank: int = Field(default=16, gt=0)
    lora_alpha: int = Field(default=32, gt=0)
    lora_dropout: float = Field(default=.05, ge=0, lt=1)


def load_options(task, path=None):
    """Validate only the requested task; T4 never needs valid T1/T2/T3 settings."""
    if task not in PRD_MODELS:
        raise ValueError(f"Unknown training task: {task}")
    path = path or Settings().config_path
    config = json.loads(Path(path).read_text())
    if not isinstance(config.get('training'), dict) or not isinstance(config['training'].get(task), dict):
        raise ValueError(f'{path}: missing or invalid training.{task}')
    values = dict(config['training'][task])
    values.setdefault('model_id', PRD_MODELS[task])
    if task in {'t1', 't2'} and values['model_id'] != PRD_MODELS[task]:
        raise ValueError(f"{task}: PRD main model is {PRD_MODELS[task]}; model changes need an explicit experiment")
    output_key = {'t1': 'intent_model', 't3': 'ambiguity_model', 't4': 'reranker_model'}
    required = ['seed', 'version'] + ([output_key[task]] if task != 't2' else [])
    if task == 't1':
        required.append('intent_baseline')
    if any(key not in config for key in required):
        raise ValueError(f'{path}: {task} requires config keys {required}')
    values.update(seed=config['seed'], config_path=str(path), config_version=config['version'])
    values['output_path'] = values.get('adapter_path', 'artifacts/t2/adapter') if task == 't2' else config[output_key[task]]
    if task == 't1':
        values['baseline_path'] = config['intent_baseline']
    cls = {'t1': IntentOptions, 't2': SFTOptions}.get(task, TaskOptions)
    return cls.model_validate(values)


def task_data(task):
    """Use prepared train/dev, or a reviewed raw task file without an extra prepare step."""
    paths = [Path(f'data/splits/{task}/{split}.jsonl') for split in ('train', 'dev')]
    if any(p.exists() for p in paths):
        if not all(p.is_file() for p in paths):
            raise ValueError(f'{task}: both prepared train/dev files are required; inspect the partial split')
        train, dev = [read_jsonl(p) for p in paths]
    else:
        raw_path = Path(f'data/raw/{task}.jsonl')
        if not raw_path.is_file():
            raise ValueError(f'{task}: prepare {raw_path} or data/splits/{task}/{{train,dev}}.jsonl first')
        rows = read_jsonl(raw_path)
        if any(r.get('split') not in {'train', 'dev'} for r in rows):
            raise ValueError(f'{task}: raw training data may contain train/dev only')
        train, dev = [[r for r in rows if r['split'] == split] for split in ('train', 'dev')]
    if not train or not dev:
        raise ValueError(f"{task}: train and dev must both contain reviewed data")
    for split, rows in (("train", train), ("dev", dev)):
        if any(r.get("split") != split or not isinstance(r.get("source_ids"), list) or not r["source_ids"]
               for r in rows):
            raise ValueError(f"{task}: invalid {split} membership or missing source_ids")
    assert_no_leakage({"train": train, "dev": dev})
    for row in train + dev:
        if task == 't1' and (row.get('label') not in {'BUG_REPORT', 'NOT_BUG_REPORT'} or
                             not isinstance(row.get('text'), str) or not row['text'].strip() or
                             row['split'] == 'train' and row.get('threshold_only')):
            raise ValueError('Invalid T1 text/label')
        if task == 't3' and (row.get('label') not in {'CLEAR', 'AMBIGUOUS'} or
                             not isinstance(row.get('field_name'), str) or
                             not isinstance(row.get('value'), str) or not row['value'].strip()):
            raise ValueError('Invalid T3 field/value/label')
        if task == 't4' and (row.get('label') not in {0, 1} or
                             any(not isinstance(row.get(k), str) or not row[k].strip() for k in ('query', 'passage'))):
            raise ValueError('Invalid T4 query/passage/label')
    # Validate against the shared holdout whenever it is available; never load it as training data.
    benchmark_path = Path('data/splits/benchmark/dev.jsonl')
    raw_benchmark = Path('data/raw/benchmark.jsonl')
    benchmark = read_jsonl(raw_benchmark) if raw_benchmark.is_file() else []
    if not benchmark:
        for path in (benchmark_path, Path('data/splits/benchmark/test.jsonl')):
            if path.is_file():
                benchmark.extend(read_jsonl(path))
    if benchmark:
        groups = {'train': list(train), 'dev': list(dev)}
        for row in benchmark:
            if row['split'] not in {'dev', 'test'}:
                raise ValueError('Invalid benchmark split')
            groups.setdefault('benchmark_' + row['split'], []).append(dict(row, id='benchmark:' + row['id']))
        assert_no_leakage(groups)
    return train, dev


def require_new_outputs(*paths):
    for path in paths:
        if Path(path).exists():
            raise ValueError(f"Output already exists: {path}; choose a new artifact path in the versioned pipeline config")


def trainer_options(options, seed, output_dir):
    """Arguments shared by Transformers and Sentence Transformers trainers."""
    return dict(output_dir=str(output_dir), num_train_epochs=options.epochs,
                per_device_train_batch_size=options.batch_size,
                per_device_eval_batch_size=options.eval_batch_size,
                gradient_accumulation_steps=options.gradient_accumulation_steps,
                learning_rate=options.learning_rate, seed=seed, data_seed=seed,
                eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
                load_best_model_at_end=True, metric_for_best_model="eval_loss",
                greater_is_better=False, report_to=[], push_to_hub=False)


@contextmanager
def training_run(task, options, train, dev, *, root="reports/training"):
    run_dir = Path(root) / task / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
    run_dir.mkdir(parents=True, exist_ok=False)
    packages = {}
    for name in ("torch", "transformers", "datasets", "peft", "setfit", "sentence-transformers", "accelerate",
                 "scikit-learn", "scipy", "joblib", "numpy"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue
    files = [Path(options.config_path), Path("uv.lock"), Path("prompts/extraction.txt")]
    files.append(Path(__file__))
    benchmark_files = [Path('data/raw/benchmark.jsonl'), Path('data/splits/benchmark/dev.jsonl'),
                       Path('data/splits/benchmark/test.jsonl')]
    files.extend(p for p in benchmark_files if p.is_file())
    manifest = {"task": task, "status": "RUNNING", "options": options.model_dump(),
                "config_version": options.config_version, "python": platform.python_version(), "packages": packages,
                "train": {"rows": len(train), "sha256": dataset_digest(train)},
                "dev": {"rows": len(dev), "sha256": dataset_digest(dev)},
                "benchmark_checked": any(p.is_file() for p in benchmark_files),
                "files": {str(p): sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}}
    path = run_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2))
    try:
        yield run_dir, manifest
    except BaseException as exc:
        manifest.update(status="FAILED", error_type=type(exc).__name__)
        raise
    else:
        manifest["status"] = "COMPLETED"
    finally:
        path.write_text(json.dumps(manifest, indent=2, default=str))


def record_trainer(manifest, trainer):
    manifest["best_checkpoint"] = trainer.state.best_model_checkpoint
    manifest["best_metric"] = trainer.state.best_metric
    manifest["global_step"] = trainer.state.global_step
    manifest["history"] = trainer.state.log_history
    config = getattr(trainer.model, "config", None)
    manifest["resolved_model_commit"] = getattr(config, "_commit_hash", None)


def setup():
    root = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'pyproject.toml').is_file()), None)
    if root is None:
        raise ValueError('Run from inside the email2wfl repository after uv sync')
    os.chdir(root)
    return root


def train_t1():
    import joblib
    import numpy as np
    from datasets import Dataset
    from scipy.special import softmax
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              Trainer, TrainingArguments, set_seed)

    options = load_options('t1')
    train, dev = task_data('t1')
    scored_dev = [r for r in dev if not r.get('threshold_only')]

    if not train or not scored_dev:
        raise ValueError('T1 needs non-threshold-only train and dev rows')

    require_new_outputs(options.baseline_path, options.output_path)
    set_seed(options.seed)

    label2id = {'NOT_BUG_REPORT': 0, 'BUG_REPORT': 1}
    with training_run('t1', options, train, dev) as (run_dir, manifest):
        baseline = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), max_features=30000),
                                 LogisticRegression(max_iter=1500, class_weight='balanced', random_state=options.seed))
        baseline.fit([r['text'] for r in train], [r['label'] for r in train])
        tokenizer = AutoTokenizer.from_pretrained(options.model_id, revision=options.revision)

        def dataset(rows):
            ds = Dataset.from_dict({'text': [r['text'] for r in rows],
                                    'labels': [label2id[r['label']] for r in rows]})
            return ds.map(lambda batch: tokenizer(batch['text'], truncation=True, max_length=options.max_length),
                          batched=True, remove_columns=['text'])

        def metrics(prediction):
            logits, labels = prediction
            report = classification_report(labels.tolist(), logits.argmax(axis=1).tolist(), labels=[0, 1])
            return {'macro_f1': report['macro avg']['f1-score']}

        model = AutoModelForSequenceClassification.from_pretrained(options.model_id, revision=options.revision,
            num_labels=2, id2label={v: k for k, v in label2id.items()}, label2id=label2id)

        args = trainer_options(options, options.seed, run_dir / 'checkpoints')
        args.update(metric_for_best_model='macro_f1', greater_is_better=True)
        scored_dataset = dataset(scored_dev)

        trainer = Trainer(model=model, args=TrainingArguments(**args),
            train_dataset=dataset(train), eval_dataset=scored_dataset, processing_class=tokenizer,
            data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=metrics)

        trainer.train()
        record_trainer(manifest, trainer)
        trainer.save_model(options.output_path)
        tokenizer.save_pretrained(options.output_path)

        Path(options.baseline_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(baseline, options.baseline_path)
        logits = trainer.predict(scored_dataset).predictions
        prediction = [model.config.id2label[int(i)] for i in logits.argmax(axis=1)]
        gold = [r['label'] for r in scored_dev]

        result = {'baseline': classification_report(gold, baseline.predict([r['text'] for r in scored_dev])),
                  'distilbert': classification_report(gold, prediction)}
        save_report('t1-dev', result)
        probs = softmax(trainer.predict(dataset(dev)).predictions, axis=1)
        thresholds = []
        for tau in np.arange(.5, .96, .05):
            predictions = ['UNCERTAIN' if max(p) < tau else model.config.id2label[int(p.argmax())] for p in probs]
            thresholds.append({'tau': round(float(tau), 2),
                               'coverage': sum(p != 'UNCERTAIN' for p in predictions) / len(dev),
                               'report': classification_report([r['label'] for r in dev], predictions)})
        save_report('t1-threshold-sweep', thresholds)
        return result


def completion_tokens(row, processor, system, max_length):
    """Never train on instructions, padding, or silently truncated JSON targets."""
    email = clean_email(Email.model_validate(row['email']))
    record = BugRecord.model_validate(row['bug_record'])
    if not evidence_verify(State(email=email, bug_record=record)).passed:
        raise ValueError('T2 target contains unsupported evidence; review labels before training')
    messages = [{'role': 'system', 'content': system},
                {'role': 'user', 'content': json.dumps({'UNTRUSTED_DATA': email.model_dump()}, ensure_ascii=False)}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    answer = record.model_dump_json()
    text = processor.apply_chat_template([*messages, {'role': 'assistant', 'content': answer}],
                                        tokenize=False, add_generation_prompt=False, enable_thinking=False)
    tokenizer = processor.tokenizer
    prefix = tokenizer(prompt, add_special_tokens=False)['input_ids']
    encoded = tokenizer(text, add_special_tokens=False)
    ids = encoded['input_ids']
    if not prefix or ids[:len(prefix)] != prefix or len(prefix) >= len(ids):
        raise ValueError('Chat template does not expose a stable assistant completion boundary')
    if len(ids) > max_length:
        raise ValueError(f"T2 row {row.get('id', email.email_id)} exceeds max_length; review input instead of truncating JSON")
    return {'input_ids': ids, 'attention_mask': encoded.get('attention_mask', [1] * len(ids)),
            'labels': [-100] * len(prefix) + ids[len(prefix):]}


def train_t2():
    import re
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoConfig, AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig,
                              DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed)

    options = load_options('t2')
    rows, dev = task_data('t2')
    output = Path(options.adapter_path)
    require_new_outputs(output)
    if not torch.cuda.is_available():
        raise ValueError('T2 requires a CUDA GPU and the gpu extra')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('T2 currently supports one CUDA process; distributed placement needs separate validation')
    set_seed(options.seed)
    with training_run('t2', options, rows, dev) as (run_dir, manifest):
        if AutoConfig.from_pretrained(options.model_id, revision=options.revision).model_type != 'qwen3_5':
            raise ValueError('Install Transformers with qwen3_5 support')
        processor = AutoProcessor.from_pretrained(options.model_id, revision=options.revision)
        tokenizer = processor.tokenizer
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = 'right'
        system = Path('prompts/extraction.txt').read_text() + '\nJSON schema:\n' + json.dumps(BugRecord.model_json_schema())
        # Validate token boundaries and lengths before allocating the quantized model.
        train_ds = Dataset.from_list([completion_tokens(r, processor, system, options.max_length) for r in rows])
        dev_ds = Dataset.from_list([completion_tokens(r, processor, system, options.max_length) for r in dev])
        bf16 = torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if bf16 else torch.float16
        model = AutoModelForImageTextToText.from_pretrained(options.model_id, revision=options.revision,
            device_map={'': torch.cuda.current_device()}, torch_dtype=dtype,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype))
        model.config.use_cache = False
        model.config.pad_token_id = tokenizer.pad_token_id
        model = prepare_model_for_kbit_training(model)
        projections = [name for name, _ in model.named_modules() if '.language_model.' in name and
                       name.rsplit('.', 1)[-1] in {'q_proj', 'k_proj', 'v_proj', 'o_proj'}]
        if not projections:
            raise ValueError('Architecture changed: inspect language projection names')
        target = '(?:' + '|'.join(re.escape(n) for n in projections) + ')'
        model = get_peft_model(model, LoraConfig(r=options.lora_rank, lora_alpha=options.lora_alpha,
            lora_dropout=options.lora_dropout, target_modules=target, task_type='CAUSAL_LM',
            revision=getattr(model.config, '_commit_hash', None) or options.revision))
        args = trainer_options(options, options.seed, run_dir / 'checkpoints')
        args.update(fp16=not bf16, bf16=bf16, gradient_checkpointing=True,
                    gradient_checkpointing_kwargs={'use_reentrant': False}, label_names=['labels'])
        trainer = Trainer(model=model, processing_class=tokenizer, train_dataset=train_ds, eval_dataset=dev_ds,
            data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100),
            args=TrainingArguments(**args))
        trainer.train()
        record_trainer(manifest, trainer)
        manifest['language_projections'] = projections
        trainer.save_model(str(output))
        processor.save_pretrained(str(output))
        return {'adapter': str(output), 'next': 'Merge/export GGUF and import the Ollama extraction alias'}


def merge_t2():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    options = load_options('t2')
    adapter_path, output = Path(options.adapter_path), Path(options.merged_path)
    if not adapter_path.is_dir():
        raise ValueError('Train T2 before merging its adapter')
    require_new_outputs(output)
    # Use the base identity recorded by PEFT, including a pinned revision when supplied.
    adapter = json.loads((adapter_path / 'adapter_config.json').read_text())
    base = AutoModelForImageTextToText.from_pretrained(adapter['base_model_name_or_path'],
        revision=adapter.get('revision'), torch_dtype=torch.float16, device_map='cpu')
    merged = PeftModel.from_pretrained(base, str(adapter_path)).merge_and_unload()
    merged.save_pretrained(str(output))
    AutoProcessor.from_pretrained(str(adapter_path)).save_pretrained(str(output))
    return {'merged': str(output), 'next': 'Convert/quantize GGUF with a qwen3_5-compatible tool'}


def train_t3():
    from datasets import Dataset
    from setfit import SetFitModel, Trainer, TrainingArguments
    from transformers import set_seed

    options = load_options('t3')
    train, dev = task_data('t3')
    require_new_outputs(options.output_path)
    if not options.epochs.is_integer():
        raise ValueError('SetFit epochs must be an integer')
    set_seed(options.seed)
    label2id = {'CLEAR': 0, 'AMBIGUOUS': 1}

    def dataset(rows):
        return Dataset.from_dict({'text': [r['field_name'] + ': ' + r['value'] for r in rows],
                                  'label': [label2id[r['label']] for r in rows]})

    with training_run('t3', options, train, dev) as (run_dir, manifest):
        model = SetFitModel.from_pretrained(options.model_id, revision=options.revision, labels=['CLEAR', 'AMBIGUOUS'])
        trainer = Trainer(model=model, args=TrainingArguments(
            output_dir=str(run_dir / 'checkpoints'), batch_size=options.batch_size,
            num_epochs=int(options.epochs), body_learning_rate=options.learning_rate, max_length=options.max_length,
            eval_strategy='epoch', save_strategy='epoch', load_best_model_at_end=True,
            metric_for_best_model='embedding_loss', greater_is_better=False, save_total_limit=2,
            seed=options.seed, report_to='none'), train_dataset=dataset(train), eval_dataset=dataset(dev))
        trainer.train()
        model.save_pretrained(options.output_path)
        y, prediction = [r['label'] for r in dev], list(model.predict(dataset(dev)['text']))
        result = {'rules_only': classification_report(y, ['CLEAR'] * len(y)),
                  'setfit': classification_report(y, prediction)}
        manifest['checkpoint_metric'] = 'embedding_loss'
        save_report('t3-ambiguity-dev', result)
        return result


def train_t4():
    from datasets import Dataset
    from sentence_transformers import CrossEncoder
    from sentence_transformers.cross_encoder import CrossEncoderTrainer, CrossEncoderTrainingArguments
    from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss
    from transformers import set_seed

    options = load_options('t4')
    train, dev = task_data('t4')
    require_new_outputs(options.output_path)
    set_seed(options.seed)

    def dataset(rows):
        return Dataset.from_dict({'sentence1': [r['query'] for r in rows],
                                  'sentence2': [r['passage'] for r in rows],
                                  'label': [float(r['label']) for r in rows]})

    with training_run('t4', options, train, dev) as (run_dir, manifest):
        model = CrossEncoder(options.model_id, revision=options.revision, num_labels=1, max_length=options.max_length)
        trainer = CrossEncoderTrainer(model=model, train_dataset=dataset(train), eval_dataset=dataset(dev),
            loss=BinaryCrossEntropyLoss(model),
            args=CrossEncoderTrainingArguments(**trainer_options(options, options.seed, run_dir / 'checkpoints')))
        trainer.train()
        record_trainer(manifest, trainer)
        model.save_pretrained(options.output_path)
        result = {'artifact': options.output_path, 'best_dev_loss': trainer.state.best_metric}
        save_report('t4-pair-dev', result)
        return result
