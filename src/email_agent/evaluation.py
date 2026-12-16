"""Dev ablations and one-shot holdout. Evaluation never approves or creates a ticket."""
import json
from pathlib import Path

from .config import Settings
from .research import (classification_report, dataset_digest, extraction_metrics, mcnemar_exact, paired_macro_f1_bootstrap,
                       read_jsonl, retrieval_metrics, verify_frozen, write_jsonl)
from .schemas import Email
from .service import AgentService

DECISIONS = ["CREATE", "CLARIFY", "REVIEW", "REJECT"]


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


def evaluate_tasks(rows, output):
    """Isolated task comparisons, using the same benchmark IDs and oracle inputs downstream."""
    import joblib
    from .schemas import BUG_FIELDS, BugRecord, State, blank_bug
    from .tasks import clean_email, evidence_verify
    from .retrieval import Retriever, timestamp, tokens
    from .bm25 import BM25Okapi
    import numpy as np

    settings = Settings(runtime_mode="model")
    service = AgentService(settings)
    config = service.config
    emails = [clean_email(Email.model_validate(r["email"])) for r in rows]
    t1_pred = [service.intent.predict(e).label for e in emails]
    baseline = joblib.load(config.intent_baseline)
    t1_base = baseline.predict([e.subject + "\n" + e.body_clean for e in emails]).tolist()
    metrics = {"t1": {"baseline": classification_report([r["intent"] for r in rows], t1_base),
                      "distilbert": classification_report([r["intent"] for r in rows], t1_pred)}}
    bug_rows = [(r, e) for r, e in zip(rows, emails, strict=True) if r["intent"] == "BUG_REPORT"]
    if not bug_rows:
        raise ValueError("No gold BUG_REPORT cases")
    t2 = {}
    for name, alias in [("base", settings.ollama_model), ("adapter", settings.ollama_extraction_model)]:
        outputs, invalid, failed = [], 0, 0
        for row, email in bug_rows:
            try:
                record = service.gateway.llm_call(prompt="prompts/extraction.txt", data=email.model_dump(),
                                                   schema=BugRecord, adapter=alias)
                state = State(email=email, bug_record=record)
                failed += len(evidence_verify(state).failed_fields)
            except Exception:
                invalid += 1
                record = blank_bug()
                outputs.append({field: {"value": None} for field in BUG_FIELDS})
                continue
            outputs.append(record.model_dump())
        t2[name] = {"fields": extraction_metrics([r["bug_record"] for r, _ in bug_rows], outputs),
                    "schema_success_rate": 1 - invalid / len(bug_rows), "unsupported_fields": failed}
    metrics["t2"] = t2
    t3_gold, t3_rule, t3_model = {}, {}, {}
    for row, email in bug_rows:
        state = State(email=email, bug_record=BugRecord.model_validate(row["bug_record"]))
        evidence_verify(state)
        result = service.checker.check(state)
        for field in config.required_fields:
            for kind, target, rules, prediction in [
                ("missing", row["missing_fields"], result.missing_fields, result.missing_fields),
                ("ambiguous", row["ambiguous_fields"], [], result.ambiguous_fields),
            ]:
                key = f"{field}:{kind}"
                t3_gold.setdefault(key, []).append(field in target)
                t3_rule.setdefault(key, []).append(field in rules)
                t3_model.setdefault(key, []).append(field in prediction)
    metrics["t3"] = {k: {"rules": classification_report(t3_gold[k], t3_rule[k]),
                          "setfit": classification_report(t3_gold[k], t3_model[k])} for k in t3_gold}
    gold, rankings = [], {"bm25": [], "hybrid_base": [], "hybrid_finetuned": []}
    base_retriever = Retriever(settings, config.model_copy(update={
        "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2"}), service.jira)
    for row, email in bug_rows:
        if not row["duplicate_keys"]:
            continue
        query = row["bug_record"]["summary"]["value"] + " " + (row["bug_record"]["actual_result"]["value"] or "")
        corpus = [i for i in service.jira.all() if i["issue_key"] != email.source_issue_key and
                  timestamp(i["created_at"]) < timestamp(email.retrieval_cutoff or email.date)]
        if not set(row["duplicate_keys"]) <= {i["issue_key"] for i in corpus}:
            raise ValueError("Duplicate gold not in historical corpus")
        bm = BM25Okapi([tokens(i["summary"] + " " + str(i["description"])) or ["_"] for i in corpus])
        rankings["bm25"].append([corpus[i]["issue_key"] for i in np.argsort(-np.asarray(bm.get_scores(tokens(query))))[:5]])
        rankings["hybrid_base"].append([c.issue_key for c in base_retriever.search(query, email).candidates])
        rankings["hybrid_finetuned"].append([c.issue_key for c in service.retriever.search(query, email).candidates])
        gold.append(row["duplicate_keys"])
    metrics["t4"] = {name: retrieval_metrics(gold, ranked) for name, ranked in rankings.items()}
    (Path(output) / "tasks.json").write_text(json.dumps(metrics, indent=2))
    return metrics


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
