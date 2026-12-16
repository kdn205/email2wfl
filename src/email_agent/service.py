import hashlib
import time

from sqlalchemy.exc import IntegrityError

from .agent import ReasoningAgent, fast_path, guard_violations, review, route
from .config import Settings
from .llm import OllamaGateway
from .retrieval import Retriever
from .schemas import Approval, Duplicates, JiraResult, Proposal, State
from .storage import Conflict, MockJira, Store
from .tasks import CompletenessChecker, Extractor, IntentClassifier, clean_email, evidence_verify


class AgentService:
    def __init__(self, settings=None, gateway=None):
        self.settings = settings or Settings()
        if self.settings.runtime_mode not in {"demo", "model"}:
            raise ValueError("RUNTIME_MODE must be demo or model")
        self.config = self.settings.pipeline()
        self.store = Store(self.settings.database_url, self.settings.audit_path)
        self.jira = MockJira(self.settings.jira_path)
        self.gateway = gateway or OllamaGateway(self.settings, self.config)
        self.intent = IntentClassifier(self.settings, self.config)
        self.extractor = Extractor(self.settings, self.gateway)
        self.checker = CompletenessChecker(self.settings, self.config)
        self.retriever = Retriever(self.settings, self.config, self.jira)
        self.agent = ReasoningAgent(self.config, self.gateway, self.extractor, self.checker, self.retriever, self.jira)

    def process(self, email, *, force_fast=False):
        fingerprint = hashlib.sha256(email.model_dump_json().encode()).hexdigest()
        try:
            state, revision, saved = self.store.get(email.email_id)
        except KeyError:
            pass
        else:
            if saved != fingerprint:
                raise Conflict("Email ID reused with different content")
            return state, revision
        started = time.perf_counter()
        state = State(email=clean_email(email), metadata={"runtime_mode": self.settings.runtime_mode,
                      "config_digest": self.config.digest, "config": self.config.model_dump(),
                      "ollama_model": self.settings.ollama_model,
                      "extraction_model": self.settings.ollama_extraction_model,
                      "force_fast": force_fast})
        try:
            state.intent = self.intent.predict(state.email)
            if state.intent.label == "NOT_BUG_REPORT":
                state.proposal = Proposal(decision="REJECT", reason="T1: not a bug report", evidence=[],
                                          clarify_question=None)
            elif state.intent.label == "UNCERTAIN":
                state.proposal = review("T1: uncertain intent")
            else:
                state.bug_record = self.extractor.extract(state.email)
                evidence_verify(state)
                self.checker.check(state)
                try:
                    state.duplicates = self.retriever.search(
                        (state.bug_record.summary.value or "") + " " + (state.bug_record.actual_result.value or ""),
                        state.email)
                except Exception as exc:
                    state.duplicates = Duplicates()
                    state.errors.append(f"T4: {type(exc).__name__}: {exc}")
                route(state, self.config)
                if state.routing.route == "REASONING" and not force_fast:
                    if self.settings.runtime_mode == "demo":
                        state.metadata["executed_path"] = "DEMO_REVIEW"
                        state.proposal = review("Demo: reasoning requires RUNTIME_MODE=model and Ollama")
                    else:
                        state.metadata["executed_path"] = "REASONING"
                        state.proposal = self.agent.run(state)
                else:
                    state.metadata["executed_path"] = "FAST"
                    state.proposal = fast_path(state)
        except Exception as exc:
            state.errors.append(f"Pipeline: {type(exc).__name__}: {exc}")
            state.proposal = review("Pipeline dependency, model or schema failure")
        violations = guard_violations(state, self.config)
        state.checks = {"hard_rule_violations": violations}
        if violations:
            state.proposal = review("Hard guards: " + ", ".join(violations))
        state.metadata["elapsed_seconds"] = time.perf_counter() - started
        try:
            revision = self.store.save(state, fingerprint)
        except (IntegrityError, Conflict):
            saved_state, revision, saved = self.store.get(email.email_id)
            if saved != fingerprint:
                raise Conflict("Email ID reused with different content")
            return saved_state, revision
        return state, revision

    def review(self, email_id, *, revision, reviewer, action, edits=None, confirmed_not_duplicate=False):
        state, current, fingerprint = self.store.get(email_id)
        if current != revision:
            raise Conflict("Stale revision")
        if state.jira is not None or state.metadata.get("creation_reserved"):
            raise Conflict("Ticket creation already reserved; retry creation, do not edit")
        if not reviewer.strip():
            raise ValueError("Reviewer identity required")
        if action not in {"approve", "decline"}:
            raise ValueError("Action must be approve or decline")
        if action == "decline":
            state.approval = Approval(status="DECLINED", reviewer=reviewer)
        else:
            if state.metadata.get("config_digest") != self.config.digest:
                raise Conflict("Config changed since processing; use a new evaluation run")
            if state.proposal.decision == "REJECT" or state.errors:
                raise ValueError("Rejected or failed pipeline cannot be approved")
            edits = edits or {}
            for name, value in edits.items():
                if name not in self.config.required_fields + ["component", "affects_version"]:
                    raise ValueError("Editable fields must be evidence-bearing bug fields")
                setattr(state.bug_record, name, value)
            evidence_verify(state)
            self.checker.check(state)
            state.duplicates = self.retriever.search(
                (state.bug_record.summary.value or "") + " " + (state.bug_record.actual_result.value or ""), state.email)
            route(state, self.config)
            state.approval = Approval(status="EDITED" if edits else "APPROVED", reviewer=reviewer,
                                      edited_fields={k: v.value or "" for k, v in edits.items()},
                                      confirmed_not_duplicate=confirmed_not_duplicate)
            violations = guard_violations(state, self.config, creating=True)
            if violations:
                raise ValueError("Cannot approve: " + ", ".join(violations))
            state.checks = {"hard_rule_violations": []}
        return state, self.store.save(state, fingerprint, current, action="human_" + action)

    def create_ticket(self, email_id, revision):
        # Serialize create/review for this run with a DB revision reservation before the external write.
        state, current, fingerprint = self.store.get(email_id)
        if current != revision:
            raise Conflict("Stale revision")
        if state.jira and state.jira.status == "VERIFIED":
            return state, current
        if state.metadata.get("config_digest") != self.config.digest:
            raise Conflict("Config changed after approval")
        evidence_verify(state)
        self.checker.check(state)
        violations = guard_violations(state, self.config, creating=True)
        if violations:
            raise ValueError("Cannot create: " + ", ".join(violations))
        key = hashlib.sha256(email_id.encode()).hexdigest()
        state.metadata["creation_reserved"] = True
        current = self.store.save(state, fingerprint, current, action="creation_reserved")
        try:
            issue = self.jira.create_approved(state, self.config)
            actual = self.jira.get(issue["issue_key"])
            if (not actual or actual["idempotency_key"] != key or actual["project"] != self.config.project
                    or actual["issue_type"] != self.config.issue_type
                    or actual["fields"] != state.bug_record.model_dump()):
                raise ValueError("Jira read-back mismatch")
            state.jira = JiraResult(idempotency_key=key, issue_key=issue["issue_key"], status="VERIFIED")
        except Exception as exc:
            state.jira = JiraResult(idempotency_key=key, status="FAILED")
            state.errors.append(f"Jira: {type(exc).__name__}: {exc}")
        return state, self.store.save(state, fingerprint, current, action="jira_readback")
