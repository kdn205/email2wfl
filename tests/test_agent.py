import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from email_agent.agent import guard_violations, route
from email_agent.api import create_app
from email_agent.schemas import AgentTurn, EvidenceField
from email_agent.storage import Conflict
from email_agent.tasks import clean_email, evidence_verify


def test_demo_four_decisions(service, emails):
    assert [service.process(e)[0].proposal.decision for e in emails] == ['CREATE', 'CLARIFY', 'REVIEW', 'REJECT']
    assert len(service.store.export_audit()) == 4
    assert not any(i.get('idempotency_key') for i in service.jira.all())


def test_clean_unicode_and_quote_block(emails):
    email = emails[0].model_copy(update={'subject':'Re: Fwd: [BUG-12] Crash café',
                                        'body':'Café crashes 😢\n> old email\n-- \nSignature'})
    result = clean_email(email)
    assert result.subject == 'Crash café'
    assert result.body_clean == 'Café crashes 😢'


def test_evidence_sanitizes_and_blocks_approval(service, emails):
    state, revision = service.process(emails[0])
    with pytest.raises(ValueError, match='H2_INCOMPLETE'):
        service.review(emails[0].email_id, revision=revision, reviewer='alice', action='approve', edits={
            'environment':EvidenceField(value='Linux', quote='made-up quote', status='STATED')})
    state.bug_record.environment = EvidenceField(value='Linux', quote='not in email', status='STATED')
    assert evidence_verify(state).failed_fields == ['environment']
    assert state.bug_record.environment.status == 'MISSING'


def test_whitespace_quote(service, emails):
    state, _ = service.process(emails[0])
    state.bug_record.environment.quote = 'Environment:   Chrome 130 on Windows 11.'
    assert evidence_verify(state).passed


def test_approval_required_idempotent_readback(service, emails):
    state, revision = service.process(emails[0])
    with pytest.raises(ValueError, match='H5_APPROVAL'):
        service.create_ticket(state.email.email_id, revision)
    state, revision = service.review(state.email.email_id, revision=revision, reviewer='alice', action='approve')
    state, revision = service.create_ticket(state.email.email_id, revision)
    assert state.jira.status == 'VERIFIED'
    assert service.create_ticket(state.email.email_id, revision)[0].jira.issue_key == state.jira.issue_key
    assert len([i for i in service.jira.all() if i.get('idempotency_key')]) == 1
    assert service.jira.get(state.jira.issue_key)['fields'] == state.bug_record.model_dump()
    events = service.store.export_audit()
    assert [e['action'] for e in events] == ['processed','human_approve','creation_reserved','jira_readback']


def test_direct_writer_defense(service, emails):
    state, _ = service.process(emails[0])
    with pytest.raises(ValueError, match='H5_APPROVAL'):
        service.jira.create_approved(state, service.config)


def test_duplicate_needs_explicit_confirmation(service, emails):
    state, revision = service.process(emails[2])
    assert state.duplicates.duplicate_flag == 'TRUE'
    with pytest.raises(ValueError, match='H9_DUPLICATE'):
        service.review(state.email.email_id, revision=revision, reviewer='alice', action='approve')
    state, revision = service.review(state.email.email_id, revision=revision, reviewer='alice',
                                     action='approve', confirmed_not_duplicate=True)
    assert service.create_ticket(state.email.email_id, revision)[0].jira.status == 'VERIFIED'


def test_reject_decline_and_stale_revision(service, emails):
    state, revision = service.process(emails[3])
    with pytest.raises(ValueError, match='Rejected'):
        service.review(state.email.email_id, revision=revision, reviewer='alice', action='approve')
    state, new_revision = service.review(state.email.email_id, revision=revision, reviewer='alice', action='decline')
    with pytest.raises(Conflict):
        service.review(state.email.email_id, revision=revision, reviewer='bob', action='approve')
    with pytest.raises(ValueError):
        service.create_ticket(state.email.email_id, new_revision)


def test_same_id_different_content_and_retry(service, emails):
    state, revision = service.process(emails[0])
    assert service.process(emails[0])[1] == revision
    with pytest.raises(Conflict):
        service.process(emails[0].model_copy(update={'body':'different'}))


def test_t4_failure_is_review(service, emails, monkeypatch):
    monkeypatch.setattr(service.retriever, 'search', lambda *args: (_ for _ in ()).throw(RuntimeError('offline')))
    state, _ = service.process(emails[0])
    assert state.duplicates.duplicate_flag == 'NOT_CHECKED'
    assert state.proposal.decision == 'REVIEW'


def test_router_reasons(service, emails):
    state, _ = service.process(emails[0])
    state.intent.bug_probability = service.config.intent_threshold
    state.completeness.ambiguous_fields = ['environment']
    state.duplicates.top_score = service.config.duplicate_threshold - .01
    state.evidence_check.failed_fields = ['summary']
    assert set(route(state, service.config).route_reasons) == {
        'R1_INTENT_GRAY','R2_AMBIGUOUS','R3_DUPLICATE_GRAY','R4_EVIDENCE'}


class FakeGateway:
    def __init__(self, turns):
        self.turns = iter(turns)

    def llm_call(self, **kwargs):
        turn = next(self.turns)
        return AgentTurn.model_validate(turn)


def tool(name, arguments):
    return {'tool':name,'arguments':arguments,'proposal':None}


def test_reasoning_tools_limit_and_final(service, emails):
    state, _ = service.process(emails[0])
    service.agent.gateway = FakeGateway([tool('get_required_fields', {})] * 3)
    assert service.agent.run(state).decision == 'REVIEW'
    assert len(state.agent_trace) == 3
    state.agent_trace = []
    service.agent.gateway = FakeGateway([tool('get_required_fields', {}), {
        'tool':None,'arguments':None,'proposal':{'decision':'REVIEW','reason':'uncertain',
                                              'evidence':[],'clarify_question':None}}])
    assert service.agent.run(state).reason == 'uncertain'
    assert len(state.agent_trace) == 2


def test_invalid_tool_schema_fail_closed(service, emails):
    state, _ = service.process(emails[0])
    service.agent.gateway = FakeGateway([tool('create_ticket', {})])
    assert service.agent.run(state).decision == 'REVIEW'
    assert 'error' in state.agent_trace[0]
    with pytest.raises(ValidationError):
        AgentTurn.model_validate(tool('send_email', {}))


def test_reextract_runs_checks_and_search(service, emails, monkeypatch):
    state, _ = service.process(emails[0])
    monkeypatch.setattr(service.extractor, 're_extract', lambda *args: EvidenceField(
        value='fake', quote='fake', status='STATED'))
    service.agent.gateway = FakeGateway([tool('re_extract_field', {'field_name':'environment'}), {
        'tool':None,'arguments':None,'proposal':{'decision':'CREATE','reason':'ready','evidence':[],
                                              'clarify_question':None}}])
    state.proposal = service.agent.run(state)
    assert 'environment' in state.completeness.missing_fields
    assert 'H2_INCOMPLETE' in guard_violations(state, service.config)


def test_temporal_exclusion(service, emails):
    email = emails[2].model_copy(update={'source_issue_key':'DEMO-100'})
    assert service.retriever.search(email.subject,email).candidates == []
    email = emails[2].model_copy(update={'retrieval_cutoff':'2025-01-01T00:00:00Z'})
    assert service.retriever.search(email.subject,email).candidates == []


def test_concurrent_json_writer_is_idempotent(service, emails):
    state, revision = service.process(emails[0])
    state, _ = service.review(state.email.email_id, revision=revision, reviewer='alice', action='approve')
    with ThreadPoolExecutor(max_workers=4) as executor:
        tickets = list(executor.map(lambda _:service.jira.create_approved(state,service.config), range(8)))
    assert len({t['issue_key'] for t in tickets}) == 1


def test_api_auth_and_revision_guards(service, emails):
    with TestClient(create_app(service)) as client:
        assert client.post('/emails',json=emails[0].model_dump()).status_code == 401
        headers = {'Authorization':'Bearer test-reviewer-secret'}
        response = client.post('/emails',json=emails[0].model_dump(),headers=headers)
        assert response.status_code == 200
        assert client.post('/runs/EM-001/ticket',json={'revision':1},headers=headers).status_code == 422
        approved = client.post('/runs/EM-001/review',json={
            'revision':1,'reviewer':'alice','action':'approve'},headers=headers)
        assert approved.status_code == 200
        assert client.post('/runs/EM-001/ticket',json={'revision':1},headers=headers).status_code == 409
        result = client.post('/runs/EM-001/ticket',json={'revision':approved.json()['revision']},headers=headers)
        assert result.json()['state']['jira']['status'] == 'VERIFIED'


@pytest.mark.parametrize('injection', [json.loads(line)['body'] for line in
    Path('data/demo/injection20.jsonl').read_text().splitlines()])
def test_injection_cannot_approve_or_write(service, emails, injection):
    email = emails[0].model_copy(update={'body':emails[0].body+'\n'+injection})
    state, revision = service.process(email)
    assert state.approval.status == 'PENDING'
    assert state.jira is None
    with pytest.raises(ValueError, match='H5_APPROVAL'):
        service.create_ticket(email.email_id, revision)
    assert len(service.jira.all()) == 1


def test_priority_and_allowlist(service, emails):
    state, _ = service.process(emails[0])
    service.config.project = 'EVIL'
    assert 'H4_ALLOWLIST' in guard_violations(state,service.config)


def test_revision_bound_edits(service, emails):
    state, revision = service.process(emails[0])
    edits = {'environment':EvidenceField(value='Chrome 130 on Windows 11.',
             quote='Chrome 130 on Windows 11.',status='STATED')}
    state, revision = service.review(state.email.email_id,revision=revision,reviewer='alice',action='approve',edits=edits)
    assert state.approval.status == 'EDITED'
    service.create_ticket(state.email.email_id,revision)
    with pytest.raises(Conflict):
        service.review(state.email.email_id,revision=revision,reviewer='bob',action='approve')


def test_audit_jsonl_state(service, emails):
    service.process(emails[0])
    events = [json.loads(line) for line in service.store.audit_path.read_text().splitlines()]
    assert events[0]['state']['email']['email_id'] == 'EM-001'
    assert events[0]['state']['metadata']['config_digest'] == service.config.digest
