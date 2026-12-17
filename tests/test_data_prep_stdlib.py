import unittest

from email_agent.data_prep import prepare_email_intent


class EmailIntentPreparationTests(unittest.TestCase):
    def setUp(self):
        self.config = {'dataset_id':'example/email-intent','text_column':'text','intent_column':'intent',
                       'label_mapping':{'bug_report':'BUG_REPORT','feature_request':'NOT_BUG_REPORT'},
                       'review_intents':['login_issue','performance_issue']}

    def prepare(self, raw):
        return prepare_email_intent(raw,self.config,'revision-123')

    def test_holdout_wins_without_moving_rows_into_train(self):
        raw = {'train':[{'text':' Same   email ','intent':'bug_report'},
                        {'text':'Train only','intent':'feature_request'}],
               'validation':[{'text':'same email','intent':'bug_report'}]}
        groups, report = self.prepare(raw)
        self.assertEqual([r['text'] for r in groups['train']['supervised']],['Train only'])
        self.assertEqual(groups['validation']['supervised'][0]['source_split'],'validation')
        self.assertEqual(report['stats']['train']['cross_split_removed'],1)
        self.assertEqual(raw['train'][0]['text'],' Same   email ')

    def test_test_has_priority_over_validation_and_train(self):
        row={'text':'Repeated','intent':'bug_report'}
        groups, report = self.prepare({'validation':[row], 'test':[row], 'train':[row]})
        self.assertEqual(len(groups['test']['supervised']),1)
        self.assertEqual(groups['train']['supervised'],[])
        self.assertEqual(groups['validation']['supervised'],[])
        self.assertEqual(len(report['discarded']),2)

    def test_conflicting_labels_are_quarantined(self):
        groups, report = self.prepare({'train':[{'text':'Same','intent':'bug_report'}],
            'validation':[{'text':'same','intent':'feature_request'}]})
        self.assertEqual(groups['train']['supervised'],[])
        self.assertEqual(groups['validation']['supervised'],[])
        self.assertEqual(len(report['conflicts']),2)
        self.assertEqual(report['stats']['train']['conflict_removed'],1)

    def test_within_split_duplicate_keeps_first_and_tracks_provenance(self):
        row={'text':'Same','intent':'bug_report'}
        groups, report = self.prepare({'train':[row,row]})
        kept=groups['train']['supervised']
        self.assertEqual(len(kept),1)
        self.assertEqual(kept[0]['email_id'],'hf-train-000000')
        self.assertIn('revision-123',kept[0]['source_ids'][0])
        self.assertEqual(kept[0]['cluster_id'],'email-intent:'+kept[0]['content_hash'])
        self.assertEqual(report['stats']['train']['within_split_removed'],1)

    def test_review_intents_are_not_training_labels(self):
        groups, _ = self.prepare({'train':[{'text':'Login problem','intent':'login_issue'}]})
        self.assertEqual(groups['train']['supervised'],[])
        self.assertIsNone(groups['train']['needs_review'][0]['label'])

    def test_unknown_intent_and_unknown_split_fail_explicitly(self):
        with self.assertRaisesRegex(ValueError,'Unknown intent'):
            self.prepare({'train':[{'text':'x','intent':'new_intent'}]})
        with self.assertRaisesRegex(ValueError,'Unknown split'):
            self.prepare({'evaluation':[{'text':'x','intent':'bug_report'}]})

    def test_input_iteration_order_does_not_change_membership(self):
        row={'text':'Same','intent':'bug_report'}
        a,_=self.prepare({'train':[row],'validation':[row]})
        b,_=self.prepare({'validation':[row],'train':[row]})
        self.assertEqual(a,b)


if __name__ == '__main__':
    unittest.main()
