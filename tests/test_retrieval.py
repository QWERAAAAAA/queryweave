"""检索评测结构测试：验证评测集覆盖与指标计算。"""

from __future__ import annotations

from queryweave.customer_service.eval.retrieval_metrics import (
    RETRIEVAL_CASES,
    _metrics,
    evaluate,
)


def test_retrieval_dataset_size():
    assert len(RETRIEVAL_CASES) >= 100
    assert sum(1 for c in RETRIEVAL_CASES if c.robust) >= 10


def test_metrics_math():
    # 命中排名 [1, 2, 0] → recall=2/3, mrr=(1+0.5+0)/3, ndcg=(1+0.63+0)/3
    m = _metrics([1, 2, 0], top_k=5)
    assert m["cases"] == 3
    assert m["recall_at_k"] == round(2 / 3, 4)
    assert m["mrr_at_k"] == round(1.5 / 3, 4)
    assert m["precision_at_k"] == round(2 / 15, 4)


def test_evaluate_reports_subsets():
    report = evaluate(top_k=5, use_expansion=True)
    assert report["mode"] == "expanded"
    assert report["cases"] == len(RETRIEVAL_CASES)
    assert report["standard"]["cases"] + report["robust"]["cases"] == report["cases"]
    assert report["recall_at_k"] > report["standard"]["recall_at_k"] * 0.9
