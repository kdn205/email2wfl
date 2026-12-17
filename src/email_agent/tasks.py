import re
from pathlib import Path

from .schemas import (BUG_FIELDS, BugRecord, Completeness, EvidenceCheck, EvidenceField, Intent,
                      blank_bug)


def normalize(text):
    return " ".join(text.split())


def clean_email(email):
    email = email.model_copy(deep=True)
    email.subject = re.sub(r"^(?:(?:re|fw|fwd):\s*)+", "", email.subject, flags=re.I)
    email.subject = re.sub(r"\[[A-Z][A-Z0-9]+-\d+\]\s*", "", email.subject)
    lines = []
    for line in email.body.splitlines():
        if re.match(r"^On .+wrote:\s*$|^-{2,}\s*Original Message\s*-{2,}$|^--\s*$", line):
            break
        if not line.lstrip().startswith(">"):
            lines.append(line)
    email.body_clean = "\n".join(lines).strip()
    return email


def evidence_verify(state):
    source = normalize(state.email.subject + "\n" + state.email.body_clean)
    failed = []
    for name in BUG_FIELDS:
        field = getattr(state.bug_record, name)
        if field.status == "STATED":
            # Literal support is necessary; semantic entailment remains a reviewer task.
            if not field.value or not field.quote or not normalize(field.quote) or normalize(field.quote) not in source:
                setattr(state.bug_record, name, EvidenceField())
                failed.append(name)
        elif field.status == "MISSING":
            setattr(state.bug_record, name, EvidenceField())
    state.evidence_check = EvidenceCheck(passed=not failed, failed_fields=failed)
    return state.evidence_check


class IntentClassifier:
    def __init__(self, settings, config):
        self.settings, self.config = settings, config
        self.model = None

    def predict(self, email):
        text = email.subject + "\n" + email.body_clean
        if self.settings.runtime_mode == "demo":
            bug = bool(re.search(r"\b(crash|bug|error|broken|fails?|freezes?)\b", text, re.I))
            nonbug = bool(re.search(r"\b(billing|refund|feature request|security concern)\b", text, re.I))
            p = 0.97 if bug and not nonbug else 0.03 if nonbug else 0.5
        elif self.settings.intent_backend == "baseline":
            import joblib
            if self.model is None:
                self.model = joblib.load(self.config.intent_baseline)
            probs = dict(zip(self.model.classes_, self.model.predict_proba([text])[0], strict=True))
            p = float(probs["BUG_REPORT"])
        elif self.settings.intent_backend == "distilbert":
            from transformers import pipeline
            if not Path(self.config.intent_model).exists():
                raise RuntimeError("T1 model missing; run training/pipeline.ipynb#01-t1")
            if self.model is None:
                self.model = pipeline("text-classification", model=self.config.intent_model, device=-1)
            scores = self.model(text, top_k=None, truncation=True)
            p = next(float(s["score"]) for s in scores if s["label"] == "BUG_REPORT")
        else:
            raise ValueError("Unknown intent backend")
        confidence = max(p, 1 - p)
        label = ("UNCERTAIN" if confidence < self.config.intent_threshold else
                 "BUG_REPORT" if p >= 0.5 else "NOT_BUG_REPORT")
        return Intent(label=label, prob=confidence, bug_probability=p)


class Extractor:
    def __init__(self, settings, gateway):
        self.settings, self.gateway = settings, gateway

    def extract(self, email):
        if self.settings.runtime_mode != "demo":
            return self.gateway.llm_call(prompt="prompts/extraction.txt", data=email.model_dump(), schema=BugRecord)
        # Explicit fixture parser; never presented as a trained extractor.
        bug = blank_bug()
        bug.summary = EvidenceField(value=email.subject, quote=email.subject, status="STATED")
        labels = {"Steps": "steps_to_reproduce", "Expected": "expected_result", "Actual": "actual_result",
                  "Environment": "environment", "Component": "component", "Version": "affects_version"}
        for label, name in labels.items():
            match = re.search(rf"^{label}:\s*(.+)$", email.body_clean, re.M)
            if match:
                setattr(bug, name, EvidenceField(value=match[1], quote=match[0], status="STATED"))
        return bug

    def re_extract(self, email, field):
        if field not in BUG_FIELDS or field == "priority":
            raise ValueError("Unsupported extraction field")
        return getattr(self.extract(email), field)


class CompletenessChecker:
    def __init__(self, settings, config):
        self.settings, self.config, self.model = settings, config, None

    def check(self, state):
        missing, ambiguous = [], []
        for name in self.config.required_fields:
            field = getattr(state.bug_record, name)
            if field.status != "STATED" or not field.value:
                missing.append(name)
                continue
            if self.settings.runtime_mode == "demo":
                vague = normalize(field.value).lower() in {"it fails", "does not work", "sometimes", "unknown"}
            else:
                from setfit import SetFitModel
                if not Path(self.config.ambiguity_model).exists():
                    raise RuntimeError("T3 model missing; train SetFit or explicitly use demo")
                if self.model is None:
                    self.model = SetFitModel.from_pretrained(self.config.ambiguity_model)
                prediction = self.model.predict([f"{name}: {field.value}"])[0]
                vague = str(prediction) == "AMBIGUOUS" or prediction == 1
            if vague:
                ambiguous.append(name)
        state.completeness = Completeness(missing_fields=missing, ambiguous_fields=ambiguous,
                                          required_complete=not missing and not ambiguous)
        return state.completeness
