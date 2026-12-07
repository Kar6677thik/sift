from sift.domain.fusion import reciprocal_rank_fusion


def test_rrf_rewards_agreement() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert [s.item_id for s in fused][:2] in (["a", "b"], ["b", "a"])
    assert fused[0].score == fused[1].score
    assert {s.item_id for s in fused} == {"a", "b", "c", "d"}


def test_rrf_limit() -> None:
    assert len(reciprocal_rank_fusion([["a", "b", "c"]], limit=2)) == 2
