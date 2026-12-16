from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Attachment(Strict):
    filename: str
    type: str


class Email(Strict):
    email_id: str = Field(min_length=1, max_length=200)
    subject: str = Field(max_length=10000)
    body: str = Field(max_length=100000)
    sender: str
    date: str
    attachments: list[Attachment] = Field(default_factory=list)
    body_clean: str = ""
    source_issue_key: str | None = None
    retrieval_cutoff: str | None = None


class EvidenceField(Strict):
    value: str | None = None
    quote: str | None = None
    status: Literal["STATED", "INFERRED", "MISSING"] = "MISSING"
    reason: str | None = None


class BugRecord(Strict):
    summary: EvidenceField
    steps_to_reproduce: EvidenceField
    expected_result: EvidenceField
    actual_result: EvidenceField
    environment: EvidenceField
    component: EvidenceField
    affects_version: EvidenceField
    priority: EvidenceField
    other_issues: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def priority_inferred(self):
        if self.priority.status != "INFERRED" or not self.priority.reason or not self.priority.value:
            raise ValueError("priority must be INFERRED with a value and reason")
        return self


def blank_bug():
    return BugRecord(**{k: EvidenceField() for k in BUG_FIELDS if k != "priority"},
                     priority=EvidenceField(value="Medium", status="INFERRED", reason="Default triage priority"))


BUG_FIELDS = ("summary", "steps_to_reproduce", "expected_result", "actual_result", "environment",
              "component", "affects_version", "priority")


class Intent(Strict):
    label: Literal["BUG_REPORT", "NOT_BUG_REPORT", "UNCERTAIN"]
    prob: float = Field(ge=0, le=1)
    bug_probability: float = Field(ge=0, le=1)


class EvidenceCheck(Strict):
    passed: bool = True
    failed_fields: list[str] = Field(default_factory=list)


class Completeness(Strict):
    missing_fields: list[str] = Field(default_factory=list)
    ambiguous_fields: list[str] = Field(default_factory=list)
    required_complete: bool = False


class Candidate(Strict):
    issue_key: str
    summary: str
    score: float = Field(ge=0, le=1)


class Duplicates(Strict):
    candidates: list[Candidate] = Field(default_factory=list, max_length=5)
    top_score: float = Field(default=0, ge=0, le=1)
    duplicate_flag: Literal["TRUE", "FALSE", "NOT_CHECKED"] = "NOT_CHECKED"


class Routing(Strict):
    route: Literal["FAST", "REASONING"]
    route_reasons: list[str]


class Proposal(Strict):
    decision: Literal["CREATE", "CLARIFY", "REVIEW", "REJECT"]
    reason: str = Field(min_length=1)
    evidence: list[str]
    clarify_question: str | None


class Approval(Strict):
    status: Literal["PENDING", "APPROVED", "EDITED", "DECLINED"] = "PENDING"
    reviewer: str | None = None
    edited_fields: dict[str, str] = Field(default_factory=dict)
    confirmed_not_duplicate: bool = False


class JiraResult(Strict):
    idempotency_key: str
    issue_key: str | None = None
    status: Literal["CREATED", "VERIFIED", "FAILED"]


class State(Strict):
    email: Email
    bug_record: BugRecord = Field(default_factory=blank_bug)
    intent: Intent | None = None
    evidence_check: EvidenceCheck = Field(default_factory=EvidenceCheck)
    completeness: Completeness = Field(default_factory=Completeness)
    duplicates: Duplicates = Field(default_factory=Duplicates)
    routing: Routing | None = None
    agent_trace: list[dict] = Field(default_factory=list)
    proposal: Proposal | None = None
    checks: dict[str, list[str]] = Field(default_factory=lambda: {"hard_rule_violations": []})
    approval: Approval = Field(default_factory=Approval)
    jira: JiraResult | None = None
    errors: list[str] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)


class ToolArgs(Strict):
    query: str | None = None
    issue_key: str | None = None
    field_name: str | None = None


class AgentTurn(Strict):
    tool: Literal["search_jira", "get_issue", "get_required_fields", "re_extract_field"] | None
    arguments: ToolArgs | None
    proposal: Proposal | None

    @model_validator(mode="after")
    def exclusive(self):
        if (self.tool is None) == (self.proposal is None):
            raise ValueError("Choose exactly one tool or final proposal")
        if self.tool is not None and self.arguments is None:
            raise ValueError("Tool requires arguments")
        return self
