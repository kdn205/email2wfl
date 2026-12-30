"""Research helpers; heavy dependencies stay outside the serving process."""
import hashlib
import json
import random
from pathlib import Path


def read_jsonl(path):
    # Not splitlines(): Jira text may contain U+2028, which is valid inside a JSON string.
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]
    if not rows:
        raise ValueError(f"Empty dataset: {path}")
    return rows


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def assert_no_leakage(groups):
    """groups: {split: rows}; cluster/source IDs must be globally stable across tasks."""
    owners, ids = {}, set()
    for split, rows in groups.items():
        for row in rows:
            if not row.get("cluster_id") or not row.get("id"):
                raise ValueError("Every row requires id and cluster_id")
            identity = row["id"]
            if identity in ids:
                raise ValueError("Duplicate row ID")
            ids.add(identity)
            keys = ["cluster:" + row["cluster_id"]]
            keys.extend("source:" + key for key in row.get("source_ids", []))
            for key in keys:
                if key in owners and owners[key] != split:
                    raise ValueError(f"Leakage: {key} in {owners[key]} and {split}")
                owners[key] = split


def dataset_digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def load_task(task, split="dev"):
    if split == "test":
        raise ValueError("Use the single final evaluation notebook for locked test")
    return read_jsonl(f"data/splits/{task}/{split}.jsonl")


def classification_report(y_true, y_pred, labels=None):
    from sklearn.metrics import classification_report as report
    return report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)


def retrieval_metrics(expected, retrieved):
    pairs = [(set(gold), ranked) for gold, ranked in zip(expected, retrieved, strict=True) if gold]
    if not pairs:
        raise ValueError("No duplicate-positive queries to evaluate")
    recalls, rr = [], []
    for gold, ranked in pairs:
        recalls.append(len(gold & set(ranked[:5])) / len(gold))
        rr.append(next((1 / (i + 1) for i, key in enumerate(ranked[:5]) if key in gold), 0))
    return {"recall_at_5": sum(recalls) / len(pairs), "mrr_at_5": sum(rr) / len(pairs), "n": len(pairs)}


def extraction_metrics(gold, predictions):
    from .schemas import BUG_FIELDS
    from .tasks import normalize
    per_field = {}
    for name in BUG_FIELDS:
        tp = fp = fn = 0
        for target, predicted in zip(gold, predictions, strict=True):
            a = normalize(target[name].get("value") or "").lower()
            b = normalize(predicted[name].get("value") or "").lower()
            tp += bool(a and a == b)
            fp += bool(b and a != b)
            fn += bool(a and a != b)
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        per_field[name] = {"precision": precision, "recall": recall,
                           "f1": 2 * precision * recall / max(1e-12, precision + recall)}
    return per_field


def paired_bootstrap(a, b, seed=42, samples=2000):
    if len(a) != len(b) or not a:
        raise ValueError("Paired nonempty observations required")
    rng = random.Random(seed)
    differences = sorted(sum(b[i] - a[i] for i in rng.choices(range(len(a)), k=len(a))) / len(a)
                         for _ in range(samples))
    return {"mean_difference": sum(y - x for x, y in zip(a, b, strict=True)) / len(a),
            "ci95": [differences[int(samples * .025)], differences[int(samples * .975)]]}


def mcnemar_exact(gold, a, b):
    from scipy.stats import binomtest
    if not (len(gold) == len(a) == len(b)) or not gold:
        raise ValueError("Aligned nonempty predictions required")
    x = sum(p == g and q != g for g, p, q in zip(gold, a, b, strict=True))
    y = sum(p != g and q == g for g, p, q in zip(gold, a, b, strict=True))
    return {"a_only": x, "b_only": y, "pvalue": binomtest(x, x + y, .5).pvalue if x + y else 1.0}


def save_report(name, report):
    path = Path("reports") / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return path


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_frozen(settings):
    import httpx
    manifest = json.loads(Path("artifacts/frozen.manifest.json").read_text())
    if manifest["config_digest"] != settings.pipeline().digest:
        raise ValueError("Config differs from frozen artifact manifest")
    for path, digest in manifest["files"].items():
        if file_digest(path) != digest:
            raise ValueError(f"Artifact changed after freeze: {path}")
    response = httpx.get(settings.ollama_base_url.rstrip("/") + "/api/tags", timeout=10)
    response.raise_for_status()
    models = {m["name"]:m["digest"] for m in response.json()["models"]}
    for alias in {settings.ollama_model, settings.ollama_extraction_model}:
        if models.get(alias) != manifest["ollama_models"].get(alias):
            raise ValueError(f"Ollama model changed after freeze: {alias}")
    return manifest


def paired_macro_f1_bootstrap(gold, a, b, labels, seed=42, samples=2000):
    from sklearn.metrics import f1_score
    if not (len(gold) == len(a) == len(b)) or not gold:
        raise ValueError("Aligned nonempty predictions required")
    rng = random.Random(seed)
    def score(target, prediction):
        return f1_score(target, prediction, labels=labels, average="macro", zero_division=0)
    differences = []
    for _ in range(samples):
        indexes = rng.choices(range(len(gold)), k=len(gold))
        y = [gold[i] for i in indexes]
        differences.append(score(y, [b[i] for i in indexes]) - score(y, [a[i] for i in indexes]))
    differences.sort()
    return {"difference": score(gold, b) - score(gold, a),
            "ci95": [differences[int(samples * .025)], differences[int(samples * .975)]]}
