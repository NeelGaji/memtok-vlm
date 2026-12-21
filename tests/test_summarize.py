import pytest

from memtok.eval.summarize import score_run, span_metrics


def row(prediction, truth, task="task_1"):
    return {"uid": prediction + truth, "task_id": task, "model_output": prediction, "ground_truth": truth}


def test_wide_spans_are_penalized():
    truth = "[[10, 11, 12]]"
    tight = span_metrics([row("[[10, 11, 12]]", truth)])
    wide = span_metrics([row("[[" + ", ".join(str(i) for i in range(0, 60)) + "]]", truth)])
    assert tight["iou"] == 1.0 and tight["first_hit"]
    assert wide["iou"] == pytest.approx(3 / 60)
    assert not wide["first_hit"]
    assert wide["width"] == 60


def test_unparseable_answer_scores_zero():
    scores = score_run([row("I think frame ten", "[[10]]"), row("[[10]]", "[[10]]")])
    assert scores["iou"] == 0.5
    assert scores["first_hit"] == 0.5
    assert scores["exact_acc"] == 0.5


def test_empty_goal_does_not_crash():
    assert span_metrics([row("[[], [5]]", "[[5]]")])["first_hit"] == 1.0
