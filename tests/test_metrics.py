import pytest

from lawrag.evaluation.metrics import hit_at_k, mean_scores, mrr_at_k, recall_at_k, score

A, B, C, X = ("D", "1"), ("D", "2"), ("D", "3"), ("D", "9")


def test_hit():
    assert hit_at_k([X, A], {A}, 1) == 0.0
    assert hit_at_k([X, A], {A}, 2) == 1.0


def test_recall_counts_share_of_expected_sections():
    assert recall_at_k([A, X, B], {A, B}, 1) == 0.5
    assert recall_at_k([A, X, B], {A, B}, 3) == 1.0
    assert recall_at_k([A, A, A], {A, B}, 3) == 0.5  # повтор раздела не засчитывается дважды


def test_mrr_uses_first_relevant_position_within_k():
    assert mrr_at_k([X, C, A], {A}, 3) == pytest.approx(1 / 3)
    assert mrr_at_k([X, C, A], {A}, 2) == 0.0
    assert mrr_at_k([A, B], {A, B}, 5) == 1.0


def test_same_section_number_in_other_document_does_not_count():
    assert hit_at_k([("OTHER", "1")], {A}, 5) == 0.0


def test_score_and_mean():
    rows = [score([A], {A}, [1, 3]), score([X], {A}, [1, 3])]
    assert set(rows[0]) == {"hit@1", "recall@1", "mrr@1", "hit@3", "recall@3", "mrr@3"}
    assert mean_scores(rows)["hit@1"] == 0.5
    assert mean_scores([]) == {}
