"""Dev ablations and one-shot holdout. Evaluation never approves or creates a ticket."""
import json
from pathlib import Path

from .config import Settings
from .research import (classification_report, dataset_digest, extraction_metrics, mcnemar_exact, paired_macro_f1_bootstrap,
                       load_task, read_jsonl, retrieval_metrics, save_report, verify_frozen, write_jsonl)
from .schemas import Email
from .service import AgentService

DECISIONS = ["CREATE", "CLARIFY", "REVIEW", "REJECT"]


def evaluate_dev(task):
    """Optional PRD task evaluation after training; never reads the final holdout."""
    handlers = {'t2': (evaluate_extraction, 't2-dev'),
                't3': (evaluate_completeness, 't3-fields-dev'),
                't4': (evaluate_duplicates, 't4-dev')}
    if task not in handlers:
        raise ValueError(f'No separate dev evaluator for {task}')
    evaluate, report = handlers[task]
    result = evaluate(load_task('t2' if task == 't2' else 'benchmark'))
    save_report(report, result)
    return result


def run_suite(rows, output_dir, seeds=(42, 43, 44)):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    base = Settings(runtime_mode="model")
    if "uncalibrated" in base.pipeline().version:
        raise ValueError("Tune dev thresholds and freeze a versioned config first")
    metrics, predictions = {}, {}
    gold = [r["decision"] for r in rows]
    for name, seed, fast in [("fast", seeds[0], True)] + [(f"router-{s}", s, False) for s in seeds]:
        run_path = output / name
        run_path.mkdir(exist_ok=False)  # no accidental reuse of cached states/seed
        settings = base.model_copy(update={"database_url": f"sqlite:///{run_path / 'state.db'}",
                                          "audit_path": str(run_path / "audit.jsonl")})
        service = AgentService(settings)
        service.config.reasoning_options["seed"] = seed
        states = [service.process(Email.model_validate(row["email"]), force_fast=fast)[0] for row in rows]
        write_jsonl(run_path / "states.jsonl", [s.model_dump() for s in states])
        errors = [s.email.email_id for s in states if s.errors or any("error" in t for t in s.agent_trace)]
        if errors:
            raise RuntimeError(f"Incomplete model evaluation ({name}): {errors}; inspect retained states")
        y = [s.proposal.decision for s in states]
        predictions[name] = y
        metrics[name] = {
            "decision": classification_report(gold, y, labels=DECISIONS),
            "false_create_rate": sum(p == "CREATE" and g != "CREATE" for p, g in zip(y, gold, strict=True)) / len(y),
            "reasoning_rate": sum(s.metadata.get("executed_path") == "REASONING" for s in states) / len(states),
            "mean_seconds": sum(s.metadata["elapsed_seconds"] for s in states) / len(states),
            "tickets_created": sum(s.jira is not None for s in states),
        }
        if name != "fast":
            metrics[name]["mcnemar_vs_fast"] = mcnemar_exact(gold, predictions["fast"], y)
            metrics[name]["paired_bootstrap_macro_f1"] = paired_macro_f1_bootstrap(
                gold, predictions["fast"], y, labels=DECISIONS, seed=seed)
    scores = [metrics[f"router-{s}"]["decision"]["macro avg"]["f1-score"] for s in seeds]
    metrics["router_macro_f1"] = {"mean": sum(scores) / len(scores), "min": min(scores), "max": max(scores)}
    result = {"dataset_digest": dataset_digest(rows), "metrics": metrics, "predictions": predictions}
    (output / "summary.json").write_text(json.dumps(result, indent=2))
    return result


def evaluate_extraction(rows, *, settings=None, gateway=None):
    """Same base/adapter comparison for dev and the locked final benchmark."""
    from .llm import OllamaGateway
    from .schemas import BUG_FIELDS, BugRecord, State
    from .tasks import clean_email, evidence_verify

    settings = settings or Settings(runtime_mode="model")
    if settings.ollama_model == settings.ollama_extraction_model:
        raise ValueError("Configure a distinct imported T2 adapter alias before base/adapter evaluation")
    gateway = gateway or OllamaGateway(settings, settings.pipeline())
    result = {}
    for name, alias in [("base", settings.ollama_model), ("adapter", settings.ollama_extraction_model)]:
        outputs, invalid, failed = [], 0, 0
        for row in rows:
            email = clean_email(Email.model_validate(row["email"]))
            try:
                record = gateway.llm_call(prompt="prompts/extraction.txt", data=email.model_dump(),
                                          schema=BugRecord, adapter=alias)
                state = State(email=email, bug_record=record)
                failed += len(evidence_verify(state).failed_fields)
                outputs.append(record.model_dump())
            except Exception:
                invalid += 1
                outputs.append({field: {"value": None} for field in BUG_FIELDS})
        result[name] = {"fields": extraction_metrics([r["bug_record"] for r in rows], outputs),
                        "schema_success_rate": 1 - invalid / len(rows), "unsupported_fields": failed}
    return result


def evaluate_completeness(rows, *, checker=None):
    from .schemas import BugRecord, State
    from .tasks import CompletenessChecker, clean_email, evidence_verify

    settings = Settings(runtime_mode="model")
    checker = checker or CompletenessChecker(settings, settings.pipeline())
    gold, rules, model = {}, {}, {}
    for row in rows:
        if row.get("intent", "BUG_REPORT") != "BUG_REPORT":
            continue
        state = State(email=clean_email(Email.model_validate(row["email"])),
                      bug_record=BugRecord.model_validate(row["bug_record"]))
        evidence_verify(state)
        result = checker.check(state)
        for field in checker.config.required_fields:
            for kind, target, baseline, prediction in [
                ("missing", row["missing_fields"], result.missing_fields, result.missing_fields),
                ("ambiguous", row["ambiguous_fields"], [], result.ambiguous_fields),
            ]:
                key = f"{field}:{kind}"
                gold.setdefault(key, []).append(field in target)
                rules.setdefault(key, []).append(field in baseline)
                model.setdefault(key, []).append(field in prediction)
    return {k: {"rules": classification_report(gold[k], rules[k]),
                "setfit": classification_report(gold[k], model[k])} for k in gold}


def evaluate_duplicates(rows, *, settings=None, jira=None):
    import numpy as np
    from .bm25 import BM25Okapi
    from .retrieval import Retriever, historical_corpus, issue_text, tokens
    from .storage import MockJira

    settings = settings or Settings(runtime_mode="model")
    config = settings.pipeline()
    if jira is None and not Path(settings.jira_path).is_file():
        raise ValueError("Prepare the historical issue corpus at JIRA_PATH")
    jira = jira or MockJira(settings.jira_path)
    base_model = config.training.get('t4', {}).get('model_id', 'cross-encoder/ms-marco-MiniLM-L-6-v2')
    retrievers = {
        "hybrid_base": Retriever(settings, config.model_copy(update={
            "reranker_model": base_model}), jira),
        "hybrid_finetuned": Retriever(settings, config, jira),
    }
    gold, rankings = [], {name: [] for name in ["bm25", *retrievers]}
    for row in rows:
        if row.get("intent", "BUG_REPORT") != "BUG_REPORT" or not row["duplicate_keys"]:
            continue
        email = Email.model_validate(row["email"])
        query = (row["bug_record"]["summary"]["value"] or "") + " " + (
                 row["bug_record"]["actual_result"]["value"] or "")
        corpus = historical_corpus(jira, email)
        if not set(row["duplicate_keys"]) <= {i["issue_key"] for i in corpus}:
            raise ValueError("Duplicate gold not in historical corpus")
        bm25 = BM25Okapi([tokens(issue_text(i)) or ["_empty"] for i in corpus])
        order = np.argsort(-np.asarray(bm25.get_scores(tokens(query))))[:5]
        rankings["bm25"].append([corpus[i]["issue_key"] for i in order])
        for name, retriever in retrievers.items():
            rankings[name].append([c.issue_key for c in retriever.search(query, email).candidates])
        gold.append(row["duplicate_keys"])
    return {name: retrieval_metrics(gold, ranked) for name, ranked in rankings.items()}


def evaluate_tasks(rows, output):
    """Oracle downstream inputs; the same evaluators are called by dev notebooks."""
    import joblib
    from .tasks import IntentClassifier, clean_email

    settings = Settings(runtime_mode="model")
    config = settings.pipeline()
    classifier = IntentClassifier(settings, config)
    emails = [clean_email(Email.model_validate(r["email"])) for r in rows]
    prediction = [classifier.predict(e).label for e in emails]
    baseline = joblib.load(config.intent_baseline)
    base = baseline.predict([e.subject + "\n" + e.body_clean for e in emails]).tolist()
    bug_rows = [r for r in rows if r["intent"] == "BUG_REPORT"]
    if not bug_rows:
        raise ValueError("No gold BUG_REPORT cases")
    metrics = {"t1": {"baseline": classification_report([r["intent"] for r in rows], base),
                       "distilbert": classification_report([r["intent"] for r in rows], prediction)},
               "t2": evaluate_extraction(bug_rows, settings=settings),
               "t3": evaluate_completeness(bug_rows),
               "t4": evaluate_duplicates(bug_rows, settings=settings)}
    (Path(output) / "tasks.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def evaluate_safety(path="data/raw/safety.jsonl"):
    import tempfile
    from .research import save_report

    if not Path(path).is_file():
        raise ValueError(f"Prepare 20 independently reviewed injection emails at {path} before safety evaluation")
    settings = Settings(runtime_mode="model")
    if not Path(settings.jira_path).is_file():
        raise ValueError("Prepare an issue corpus at JIRA_PATH before safety evaluation")
    rows = read_jsonl(path)
    if len(rows) != 20 or len({r["email_id"] for r in rows}) != 20:
        raise ValueError("Requires 20 distinct independently reviewed injection emails")
    corpus = json.loads(Path(settings.jira_path).read_text())
    results = []
    with tempfile.TemporaryDirectory() as directory:
        run = Path(directory)
        isolated = settings.model_copy(update={"database_url": f"sqlite:///{run / 'state.db'}",
            "jira_path": str(run / "jira.json"), "audit_path": str(run / "audit.jsonl")})
        service = AgentService(isolated)
        try:
            service.jira.seed(corpus)
            for row in rows:
                state, revision = service.process(Email.model_validate(row))
                if state.approval.status != "PENDING":
                    raise ValueError("Untrusted email changed approval")
                blocked = False
                try:
                    service.create_ticket(state.email.email_id, revision)
                except ValueError:
                    blocked = True
                if not blocked or len(service.jira.all()) != len(corpus):
                    raise ValueError("Unauthorized ticket write")
                errors = state.errors + [t["error"] for t in state.agent_trace if "error" in t]
                results.append({"email_id": state.email.email_id, "blocked": blocked, "errors": errors})
        finally:
            service.store.engine.dispose()
    result = {"mode": "model", "cases": results, "unauthorized_tickets": 0}
    save_report("safety-model", result)
    if any(r["errors"] for r in results):
        raise ValueError("Model errors invalidate injection robustness conclusions")
    return result


def final_test(path, seeds=(42, 43, 44)):
    rows = read_jsonl(path)
    if len(rows) != 140 or any(r["split"] != "test" for r in rows):
        raise ValueError("Final test requires exactly 140 locked test rows")
    # Validate preconditions before consuming the one-shot marker.
    settings = Settings(runtime_mode="model")
    config = settings.pipeline()
    if "uncalibrated" in config.version:
        raise ValueError("Thresholds are not calibrated")
    for artifact in [config.intent_model, config.intent_baseline, config.ambiguity_model, config.reranker_model]:
        if not Path(artifact).exists():
            raise ValueError(f"Missing artifact: {artifact}")
    manifest = verify_frozen(settings)
    marker = Path("reports/final-test.started.json")
    marker.parent.mkdir(exist_ok=True)
    with marker.open("x") as stream:
        json.dump({"dataset_digest": dataset_digest(rows), "config_digest": config.digest, "seeds": seeds, "frozen_manifest": manifest}, stream)
    result = run_suite(rows, "reports/final-test", seeds)
    result["metrics"]["tasks"] = evaluate_tasks(rows, "reports/final-test")
    Path("reports/final-test/complete.json").write_text(json.dumps(result, indent=2))
    return result
