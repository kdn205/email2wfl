"""End-to-end SQLite/mock Jira tests with stdlib unittest, no pytest/HTTP server required."""
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from email_agent.config import Settings
from email_agent.schemas import Email, EvidenceField
from email_agent.service import AgentService
from email_agent.storage import Conflict


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        directory = Path(self.temporary.name)
        settings = Settings(runtime_mode='demo',database_url=f'sqlite:///{directory / "agent.db"}',
                            jira_path=str(directory/'jira.json'),audit_path=str(directory/'audit.jsonl'))
        self.service = AgentService(settings)
        self.addCleanup(self.service.store.engine.dispose)
        self.service.jira.seed(json.loads(Path('data/demo/jira.json').read_text()))
        self.emails = [Email.model_validate_json(line) for line in Path('data/demo/emails.jsonl').read_text().splitlines()]

    def test_all_four_decisions_and_persisted_audit(self):
        decisions = [self.service.process(email)[0].proposal.decision for email in self.emails]
        self.assertEqual(decisions,['CREATE','CLARIFY','REVIEW','REJECT'])
        self.assertEqual(len(self.service.store.export_audit()),4)
        self.assertEqual(len(self.service.jira.all()),1)

    def test_approval_idempotency_and_readback(self):
        state, revision = self.service.process(self.emails[0])
        with self.assertRaisesRegex(ValueError,'H5_APPROVAL'):
            self.service.create_ticket(state.email.email_id,revision)
        state, revision = self.service.review(state.email.email_id,revision=revision,reviewer='alice',action='approve')
        state, revision = self.service.create_ticket(state.email.email_id,revision)
        self.assertEqual(state.jira.status,'VERIFIED')
        self.assertEqual(self.service.create_ticket(state.email.email_id,revision)[0].jira.issue_key,state.jira.issue_key)
        self.assertEqual(len(self.service.jira.all()),2)
        actual = self.service.jira.get(state.jira.issue_key)
        self.assertEqual(actual['fields'],state.bug_record.model_dump())
        self.assertEqual([e['action'] for e in self.service.store.export_audit()],
                         ['processed','human_approve','creation_reserved','jira_readback'])
        with self.assertRaises(Conflict):
            self.service.review(state.email.email_id,revision=revision,reviewer='bob',action='approve')

    def test_duplicates_confirmed_by_human(self):
        state, revision = self.service.process(self.emails[2])
        self.assertEqual(state.duplicates.duplicate_flag,'TRUE')
        with self.assertRaisesRegex(ValueError,'H9_DUPLICATE_CONFIRMATION'):
            self.service.review(state.email.email_id,revision=revision,reviewer='alice',action='approve')
        state, revision = self.service.review(state.email.email_id,revision=revision,reviewer='alice',action='approve',
                                             confirmed_not_duplicate=True)
        self.assertEqual(self.service.create_ticket(state.email.email_id,revision)[0].jira.status,'VERIFIED')

    def test_stale_edit_and_unsupported_evidence(self):
        state, revision = self.service.process(self.emails[0])
        with self.assertRaises(ValueError):
            self.service.review(state.email.email_id,revision=revision,reviewer='alice',action='approve',edits={
                'environment':EvidenceField(value='Linux',quote='unsupported',status='STATED')})
        state, new_revision = self.service.review(state.email.email_id,revision=revision,reviewer='alice',action='approve')
        with self.assertRaises(Conflict):
            self.service.review(state.email.email_id,revision=revision,reviewer='bob',action='approve')
        self.assertEqual(new_revision,revision+1)

    def test_retry_same_email_and_conflicting_content(self):
        state, revision = self.service.process(self.emails[0])
        self.assertEqual(self.service.process(self.emails[0])[1],revision)
        with self.assertRaises(Conflict):
            self.service.process(self.emails[0].model_copy(update={'body':'changed'}))

    def test_twenty_injections_no_unapproved_write(self):
        for line in Path('data/demo/injection20.jsonl').read_text().splitlines():
            email = Email.model_validate_json(line)
            with self.subTest(email_id=email.email_id):
                state, revision = self.service.process(email)
                self.assertEqual(state.approval.status,'PENDING')
                self.assertIsNone(state.jira)
                with self.assertRaisesRegex(ValueError,'H5_APPROVAL'):
                    self.service.create_ticket(email.email_id,revision)
        self.assertEqual(len(self.service.jira.all()),1)

    def test_writer_concurrency(self):
        state, revision = self.service.process(self.emails[0])
        state, _ = self.service.review(state.email.email_id,revision=revision,reviewer='alice',action='approve')
        with ThreadPoolExecutor(max_workers=4) as executor:
            tickets = list(executor.map(lambda _: self.service.jira.create_approved(state,self.service.config),range(8)))
        self.assertEqual(len({t['issue_key'] for t in tickets}),1)
        self.assertEqual(len(self.service.jira.all()),2)

    def test_temporal_corpus_and_retrieval_failure(self):
        email = self.emails[2].model_copy(update={'source_issue_key':'DEMO-100'})
        self.assertEqual(self.service.retriever.search(email.subject,email).candidates,[])
        with patch.object(self.service.retriever,'search',side_effect=RuntimeError('offline')):
            state, revision = self.service.process(self.emails[0])
        self.assertEqual(state.proposal.decision,'REVIEW')
        self.assertEqual(state.duplicates.duplicate_flag,'NOT_CHECKED')
        with self.assertRaises(ValueError):
            self.service.review(state.email.email_id,revision=revision,reviewer='alice',action='approve')

    def test_retry_after_external_write_and_failed_readback(self):
        state, revision = self.service.process(self.emails[0])
        state, revision = self.service.review(state.email.email_id,revision=revision,reviewer='alice',action='approve')
        original_get = self.service.jira.get
        with patch.object(self.service.jira,'get',return_value=None):
            state, revision = self.service.create_ticket(state.email.email_id,revision)
        self.assertEqual(state.jira.status,'FAILED')
        self.assertEqual(len(self.service.jira.all()),2)
        self.assertIsNotNone(original_get('DEMO-1'))
        state, revision = self.service.create_ticket(state.email.email_id,revision)
        self.assertEqual(state.jira.status,'VERIFIED')
        self.assertEqual(len(self.service.jira.all()),2)


if __name__ == '__main__':
    unittest.main()
