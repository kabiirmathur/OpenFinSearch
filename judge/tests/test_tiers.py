"""McNemar tiers: exact p-values, Holm adjustment, and tools grouped with their tier leader."""
import math

from judge.tiers import holm, mcnemar, task_outcomes, tiers


def test_mcnemar_exact():
    assert mcnemar(0, 0) == 1.0
    assert math.isclose(mcnemar(10, 0), 2 / 2 ** 10)
    assert math.isclose(mcnemar(3, 3), 1.0)


def test_holm_step_down():
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


def outcomes(pattern):
    return {(str(i), 0): c == "1" for i, c in enumerate(pattern)}


def test_tiers_group_tools_the_test_cannot_separate():
    lead = outcomes("1" * 40)
    close = outcomes("1" * 38 + "00")        # 2 discordant pairs: same tier as the leader
    far = outcomes("1" * 20 + "0" * 20)      # 20 discordant pairs: next tier
    farther = outcomes("1" * 19 + "0" * 21)  # one answer from far: joins far's tier
    t = tiers({"lead": lead, "close": close, "far": far, "farther": farther})
    assert [t[v]["tier"] for v in ("lead", "close", "far", "farther")] == [1, 1, 2, 2]
    assert t["close"]["vs_leader"][0] == "lead" and t["farther"]["vs_leader"][0] == "far"
    assert t["lead"]["vs_leader"] is None and next(iter(t)) == "lead"


def test_outcomes_follow_the_board_rules():
    rows = [{"question_id": "a", "vendor": "x", "repeat": 0, "task": "t", "correct": True},
            {"question_id": "b", "vendor": "x", "repeat": 0, "task": "t", "correct": True, "judge_error": "parse"},
            {"question_id": "c", "vendor": "x", "repeat": 0, "task": "t", "correct": True,
             "searches": [{"status": "error", "error": "HTTP 503"}]}]
    assert task_outcomes(rows)["t"]["x"] == {("a", 0): True, ("c", 0): False}   # b left out; c the vendor's failure
