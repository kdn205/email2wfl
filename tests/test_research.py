import pytest

from email_agent.research import assert_no_leakage, paired_bootstrap, retrieval_metrics


def test_leakage_cluster_and_source():
    with pytest.raises(ValueError, match='Leakage'):
        assert_no_leakage({'train':[{'id':'1','cluster_id':'same'}],
                           'test':[{'id':'2','cluster_id':'same'}]})
    with pytest.raises(ValueError, match='Leakage'):
        assert_no_leakage({'train':[{'id':'1','cluster_id':'a','source_ids':['JIRA-1']}],
                           'dev':[{'id':'2','cluster_id':'b','source_ids':['JIRA-1']}]})


def test_retrieval_metrics():
    result = retrieval_metrics([['A','B'], ['C']], [['A','X'], ['X','C']])
    assert result['recall_at_5'] == .75
    assert result['mrr_at_5'] == .75
    assert paired_bootstrap([0,1],[1,1],samples=100)['mean_difference'] == .5
