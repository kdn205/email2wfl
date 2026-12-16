import re

from .schemas import AgentTurn, Duplicates, Proposal, Routing
from .tasks import evidence_verify


def review(reason):
    return Proposal(decision="REVIEW", reason=reason, evidence=[], clarify_question=None)


def route(state, config):
    reasons = []
    if config.intent_threshold <= state.intent.bug_probability < config.intent_threshold + config.intent_delta:
        reasons.append("R1_INTENT_GRAY")
    if state.completeness.ambiguous_fields:
        reasons.append("R2_AMBIGUOUS")
    if (state.duplicates.duplicate_flag != "NOT_CHECKED" and
            config.duplicate_threshold - config.duplicate_delta <= state.duplicates.top_score < config.duplicate_threshold):
        reasons.append("R3_DUPLICATE_GRAY")
    if state.evidence_check.failed_fields:
        reasons.append("R4_EVIDENCE")
    env, version = state.bug_record.environment.value, state.bug_record.affects_version.value
    if env and version:
        versions = re.findall(r"\b\d+\.\d+(?:\.\d+)?\b", env)
        if versions and version not in versions:
            reasons.append("R4_VERSION_CONFLICT")
    state.routing = Routing(route="REASONING" if reasons else "FAST", route_reasons=reasons or ["NO_UNCERTAINTY"])
    return state.routing


def fast_path(state):
    if state.duplicates.duplicate_flag == "TRUE":
        return review("F1: possible duplicate; reviewer confirmation required")
    if state.duplicates.duplicate_flag == "NOT_CHECKED":
        return review("F2: duplicate search unavailable")
    if not state.completeness.required_complete:
        fields = state.completeness.missing_fields + state.completeness.ambiguous_fields
        question = "Please provide or clarify: " + ", ".join(fields) + "."
        return Proposal(decision="CLARIFY", reason="F3: incomplete report", evidence=fields, clarify_question=question)
    return Proposal(decision="CREATE", reason="F4: complete report, no known duplicate",
                    evidence=["Verified email quotes"], clarify_question=None)


def guard_violations(state, config, *, creating=False):
    violations = []
    is_create = creating or (state.proposal and state.proposal.decision == "CREATE")
    if is_create:
        if not state.intent or state.intent.label != "BUG_REPORT":
            violations.append("H1_INTENT")
        if not state.completeness.required_complete:
            violations.append("H2_INCOMPLETE")
        if state.duplicates.duplicate_flag == "NOT_CHECKED":
            violations.append("DUPLICATES_UNAVAILABLE")
    if not state.evidence_check.passed:
        violations.append("H3_EVIDENCE")
    if (config.project not in config.allowed_projects or config.issue_type not in config.allowed_issue_types
            or state.bug_record.priority.value not in config.allowed_priorities):
        violations.append("H4_ALLOWLIST")
    if state.routing and "R4_VERSION_CONFLICT" in state.routing.route_reasons:
        violations.append("VERSION_CONFLICT")
    if creating:
        if state.approval.status not in {"APPROVED", "EDITED"} or not state.approval.reviewer:
            violations.append("H5_APPROVAL")
        if state.duplicates.duplicate_flag == "TRUE" and not state.approval.confirmed_not_duplicate:
            violations.append("H9_DUPLICATE_CONFIRMATION")
    if state.proposal and state.proposal.decision == "CLARIFY" and not state.proposal.clarify_question:
        violations.append("H8_CLARIFY_QUESTION")
    return violations


class ReasoningAgent:
    def __init__(self, config, gateway, extractor, checker, retriever, jira):
        self.config, self.gateway, self.extractor = config, gateway, extractor
        self.checker, self.retriever, self.jira = checker, retriever, jira

    def run(self, state):
        for iteration in range(self.config.max_agent_rounds):
            entry = {"round": iteration + 1}
            try:
                turn = self.gateway.llm_call(prompt="prompts/reasoning.txt", data=state.model_dump(),
                                             schema=AgentTurn, thinking=True)
                if turn.proposal:
                    entry.update(tool="final", arguments={}, result=turn.proposal.model_dump())
                    state.agent_trace.append(entry)
                    return turn.proposal
                args = turn.arguments.model_dump(exclude_none=True)
                entry.update(tool=turn.tool, arguments=args)
                if turn.tool == "search_jira" and set(args) == {"query"} and args["query"].strip():
                    result = self.retriever.search(args["query"], state.email)
                    # A rewritten query cannot erase an existing high-confidence duplicate.
                    if result.top_score >= state.duplicates.top_score:
                        state.duplicates = result
                    entry["result"] = result.model_dump()
                elif turn.tool == "get_issue" and set(args) == {"issue_key"}:
                    permitted = {c.issue_key for c in state.duplicates.candidates}
                    if args["issue_key"] not in permitted:
                        raise ValueError("Issue outside time-filtered candidates")
                    entry["result"] = self.jira.get(args["issue_key"])
                elif turn.tool == "get_required_fields" and not args:
                    entry["result"] = self.config.required_fields
                elif turn.tool == "re_extract_field" and set(args) == {"field_name"}:
                    field = args["field_name"]
                    value = self.extractor.re_extract(state.email, field)
                    setattr(state.bug_record, field, value)
                    evidence_verify(state)
                    self.checker.check(state)
                    # Re-extraction changes retrieval input; recheck duplicates immediately.
                    state.duplicates = self.retriever.search(
                        (state.bug_record.summary.value or "") + " " + (state.bug_record.actual_result.value or ""),
                        state.email,
                    )
                    route(state, self.config)
                    entry["result"] = value.model_dump()
                else:
                    raise ValueError("Invalid tool arguments")
                state.agent_trace.append(entry)
            except Exception as exc:
                entry["error"] = f"{type(exc).__name__}: {exc}"
                state.agent_trace.append(entry)
                if entry.get("tool") in {"search_jira", "re_extract_field"}:
                    state.duplicates = Duplicates()
                return review("H7/H8: agent tool, model or schema failure")
        return review("H7: maximum 3 reasoning iterations reached")
