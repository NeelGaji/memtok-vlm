from memtok.eval.metrics import calculate_relaxed_match, exact_match, parse_list_string, score_rows


def test_parse_and_scores():
    assert parse_list_string("[[12, 13], [40]]") == [[12, 13], [40]]
    assert parse_list_string("garbage") == []
    assert exact_match("[[12, 13]]", " [[12, 13]] ")
    assert not exact_match("[[12, 13]]", "[[12,13]]")
    assert calculate_relaxed_match([[1, 2], [5]], [[1, 3], [5]]) == 0.5
    assert calculate_relaxed_match([[1, 2]], [[1], [5]]) == 0.0
    m = score_rows([{"ground_truth": "[[1, 2]]", "model_output": "[[1, 2]]"},
                    {"ground_truth": "[[1, 2]]", "model_output": "nope"}])
    assert m["exact_acc"] == 0.5 and m["parse_fail_rate"] == 0.5
