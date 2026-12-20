from memtok.eval.analyze import error_type


def test_error_types():
    assert error_type("[[1, 2]]", "[[1, 2]]") == "correct"
    assert error_type("[[1, 2]]", "x") == "parse_failure"
    assert error_type("[[1, 2]]", "[[1], [2]]") == "wrong_goal_count"
    assert error_type("[[10]]", "[[11]]") == "off_by_1_2"
    assert error_type("[[10]]", "[[50]]") == "no_overlap"
    assert error_type("[[1, 2]]", "[[1, 9]]") == "partial_overlap"
