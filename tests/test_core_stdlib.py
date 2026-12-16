"""Core invariants; runnable with unittest without ML, DB or HTTP dependencies."""
import json
import unittest
from pathlib import Path

from pydantic import ValidationError

from email_agent.agent import ReasoningAgent, fast_path, guard_violations, route
from email_agent.config import Settings
from email_agent.research import assert_no_leakage, paired_bootstrap, retrieval_metrics
from email_agent.schemas import (AgentTurn, Duplicates, Email, EvidenceField, Intent, State)
from email_agent.tasks import CompletenessChecker, Extractor, clean_email, evidence_verify


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(runtime_mode='demo')
        self.config = self.settings.pipeline()
        email = Email.model_validate_json(Path('data/demo/emails.jsonl').read_text().splitlines()[0])
        self.state = State(email=clean_email(email))
        self.extractor = Extractor(self.settings, None)
        self.state.bug_record = self.extractor.extract(self.state.email)
        self.state.intent = Intent(label='BUG_REPORT',prob=.97,bug_probability=.97)
        self.checker = CompletenessChecker(self.settings, self.config)
        evidence_verify(self.state)
        self.checker.check(self.state)
        self.state.duplicates = Duplicates(duplicate_flag='FALSE')

    def test_fast_create_requires_approval_at_write(self):
        self.assertEqual(fast_path(self.state).decision,'CREATE')
        self.assertIn('H5_APPROVAL',guard_violations(self.state,self.config,creating=True))

    def test_unmatched_quote_is_erased(self):
        self.state.bug_record.environment = EvidenceField(value='Linux',quote='unsupported',status='STATED')
        self.assertEqual(evidence_verify(self.state).failed_fields,['environment'])
        self.assertIsNone(self.state.bug_record.environment.value)
        self.checker.check(self.state)
        self.assertEqual(fast_path(self.state).decision,'CLARIFY')

    def test_whitespace_only_quote_rejected(self):
        self.state.bug_record.summary.quote = '   '
        self.assertFalse(evidence_verify(self.state).passed)

    def test_normalized_quote_and_unicode(self):
        self.state.bug_record.environment.quote = 'Chrome 130   on Windows 11.'
        self.assertTrue(evidence_verify(self.state).passed)
        email = self.state.email.model_copy(update={'body':'Café 😢\n> old\n-- \nbye', 'subject':'Re: Fwd: Crash'})
        result = clean_email(email)
        self.assertEqual(result.body_clean,'Café 😢')
        self.assertEqual(result.subject,'Crash')

    def test_not_checked_duplicate_never_fast_create(self):
        self.state.duplicates = Duplicates()
        self.assertEqual(fast_path(self.state).decision,'REVIEW')
        self.assertIn('DUPLICATES_UNAVAILABLE',guard_violations(self.state,self.config,creating=True))

    def test_router_all_four_reasons(self):
        self.state.intent.bug_probability = .75
        self.state.completeness.ambiguous_fields = ['summary']
        self.state.duplicates.top_score = .75
        self.state.evidence_check.failed_fields = ['environment']
        result = route(self.state,self.config)
        self.assertEqual(result.route,'REASONING')
        self.assertEqual(len(result.route_reasons),4)

    def test_inferred_required_information_is_incomplete(self):
        self.state.bug_record.environment = EvidenceField(value='Linux', status='INFERRED', reason='guess')
        self.assertFalse(self.checker.check(self.state).required_complete)

    def test_agent_max_three_and_invalid_tool(self):
        class Gateway:
            def llm_call(self, **kwargs):
                return AgentTurn.model_validate({'tool':'get_required_fields','arguments':{},'proposal':None})
        agent = ReasoningAgent(self.config,Gateway(),self.extractor,self.checker,None,None)
        self.assertEqual(agent.run(self.state).decision,'REVIEW')
        self.assertEqual(len(self.state.agent_trace),3)
        with self.assertRaises(ValidationError):
            AgentTurn.model_validate({'tool':'create_ticket','arguments':{},'proposal':None})

    def test_duplicate_confirm_and_allowlist(self):
        self.state.duplicates.duplicate_flag = 'TRUE'
        violations = guard_violations(self.state,self.config,creating=True)
        self.assertIn('H9_DUPLICATE_CONFIRMATION',violations)
        self.config.project = 'EVIL'
        self.assertIn('H4_ALLOWLIST',guard_violations(self.state,self.config))

    def test_leakage_and_metrics(self):
        with self.assertRaises(ValueError):
            assert_no_leakage({'train':[{'id':'1','cluster_id':'same'}],
                              'dev':[{'id':'2','cluster_id':'same'}]})
        result = retrieval_metrics([['A','B'],['C']],[['A'],['X','C']])
        self.assertEqual(result['recall_at_5'],.75)
        self.assertEqual(result['mrr_at_5'],.75)
        self.assertEqual(paired_bootstrap([0,1],[1,1],samples=100)['mean_difference'],.5)

    def test_config_invalid_required_fields(self):
        data = json.loads(Path('configs/pipeline.v1.json').read_text())
        data['required_fields'] = ['priority']
        with self.assertRaises(ValidationError):
            type(self.config).model_validate(data)


if __name__ == '__main__':
    unittest.main()
