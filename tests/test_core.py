import numpy as np
import pandas as pd
import pytest

from llm_router import two_stage
from llm_router.answers import agreement, asked_answer, final_answer, has_options, unwrap
from llm_router.bundle import Router
from llm_router.config import ROOT
from llm_router.data import add_split, grade_maths, task_family
from llm_router.evaluate import against_random
from llm_router.features import ANSWER_NAMES, QUESTION_NAMES, answer_features, question_features
from llm_router.policy import Outcomes, cost_to_reach, curve, gain_captured, quality_at_cost
from llm_router.recent import twin_groups

CHOICE = "Which one?\nA) red\nB) blue\nC) green"


def outcomes(cheap, strong, cheap_cost=1.0, strong_cost=10.0):
    n = len(cheap)
    return Outcomes(
        np.array(cheap, float),
        np.full(n, cheap_cost),
        np.array(strong, float),
        np.full(n, strong_cost),
    )


def test_curve_starts_at_cheap_and_ends_at_strong():
    cost, quality = curve(np.array([3.0, 2, 1]), outcomes([0, 1, 1], [1, 1, 0]))
    assert (cost[0], cost[-1]) == (1, 10)
    assert quality == pytest.approx([2 / 3, 1, 1, 2 / 3])


def test_perfect_scores_capture_everything_and_equal_scores_nothing():
    rng = np.random.default_rng(1)
    cheap = rng.integers(0, 2, 4000)
    strong = np.maximum(cheap, rng.integers(0, 2, 4000))
    o = outcomes(cheap, strong)
    gain = strong - cheap
    best_cost, best_quality = curve(gain, o)
    ends = (1, cheap.mean()), (10, strong.mean())
    best = best_cost, np.maximum.accumulate(best_quality)
    assert gain_captured(gain, o, *ends, best) == pytest.approx(1)
    assert abs(gain_captured(np.zeros(4000), o, *ends, best)) < 0.08


def test_equal_scores_do_not_follow_file_order():
    # The first half of the file gains, the second half does not.
    o = outcomes([0] * 500 + [1] * 500, [1] * 1000)
    cost, quality = curve(np.zeros(1000), o)
    assert quality_at_cost(cost, quality, 5.5) == pytest.approx(0.75, abs=0.05)


def test_unreachable_targets_are_not_numbers():
    cost, quality = curve(np.array([1.0, 0]), outcomes([0, 0], [1, 0]))
    assert np.isnan(cost_to_reach(cost, quality, 0.9)) and np.isnan(
        quality_at_cost(cost, quality, 99)
    )


def test_two_stage_bills_each_path_correctly():
    costs = two_stage.Costs(np.full(4, 1.0), np.full(4, 0.5), np.full(4, 20.0))
    limits = two_stage.Thresholds(direct=9, skip=1, escalate=5)
    got = two_stage.apply(
        limits, np.array([9, 1, 5, 5.0]), np.array([0, 9, 9, 0.0]), np.zeros(4), np.ones(4), costs
    )
    assert got["per_prompt_cost"].tolist() == [20, 1, 21.5, 1.5]
    assert got["per_prompt_quality"].tolist() == [1, 0, 1, 0]


def test_fitted_thresholds_respect_the_budget():
    rng = np.random.default_rng(0)
    cheap, strong = rng.integers(0, 2, 500).astype(float), np.ones(500)
    score = 1 - cheap + rng.normal(0, 0.5, 500)
    costs = two_stage.Costs(np.full(500, 1.0), np.full(500, 0.5), np.full(500, 20.0))
    limits = two_stage.fit(8.0, score, score, cheap, strong, costs)
    assert two_stage.apply(limits, score, score, cheap, strong, costs)["cost"] <= 8.0


@pytest.mark.parametrize(
    "reply, letter", [("B", "B"), ("The answer is C) green", "C"), ("red", "")]
)
def test_letter_is_read_from_multiple_choice_replies(reply, letter):
    assert final_answer(CHOICE, reply) == letter


def test_number_is_read_from_the_last_line():
    assert final_answer("How many?", "3 boxes of 4.\nSo there are 1,200 pens.") == "1200"


def test_agreement():
    assert agreement(CHOICE, "A", "A) red") == 1
    assert agreement(CHOICE, "A", "B") == 0
    assert agreement("How many?", "It is 12.", "The total is 12") == 1
    assert 0 < agreement("Describe", "a small red car", "a small blue car") < 1
    assert agreement("Describe", "", "something") == 0


@pytest.mark.parametrize(
    "reply, answer",
    [
        ("First B looks right.\n\n**Answer:** $C", "C"),
        ("Explanation: ...\nAnswer: 42\nConfidence: 60%", "42"),
        (r"So \boxed{1}. No, \boxed{\dfrac{\sqrt{6}}{4}}.", r"\frac{\sqrt{6}}{4}"),
        ("It was January 2008.", "It was January 2008."),
    ],
)
def test_the_marked_final_answer_is_found(reply, answer):
    assert asked_answer(reply) == answer


@pytest.mark.parametrize(
    "prompt, choice",
    [
        (CHOICE, True),
        ("Which one?\nA. red\nB. blue", True),
        ("Who won in 1990?", False),
        ("A. Turing was born where?", False),
    ],
)
def test_multiple_choice_is_recognised(prompt, choice):
    assert has_options(prompt) == choice


def test_unwrap_reads_lists_without_running_code():
    assert unwrap("['hello', 'there']") == "hello\nthere"
    assert unwrap("[__import__('os').getcwd()]") == "[__import__('os').getcwd()]"


def test_maths_grading_uses_only_the_last_line():
    assert grade_maths("5 + 7 = 12\nSo she earns 15 dollars in 3 weeks.", 15) == 1
    assert grade_maths("The answer 15 is tempting\nbut it is 14.", 15) == 0


def test_feature_lengths_match_their_names():
    assert len(question_features("hi")) == len(QUESTION_NAMES)
    assert len(answer_features("hi", "")) == len(ANSWER_NAMES)


def test_split_keeps_repeats_together_and_balances_tasks():
    table = pd.DataFrame(
        {"prompt": [f"q{i // 2} text" for i in range(400)], "task": ["x"] * 200 + ["y"] * 200}
    )
    config = {"seed": 1, "split": {"train": 0.6, "valid": 0.2, "test": 0.2}}
    done = add_split(table, config)
    assert (done.groupby("group")["split"].nunique() == 1).all()
    shares = done.groupby("task")["split"].value_counts(normalize=True)
    assert shares["x", "train"] == pytest.approx(0.6, abs=0.02)


def test_near_twins_share_a_group():
    questions = [
        "Who won the Eddington Medal in 1993?",
        "Who won the Eddington Medal in 1970?",
        "What is the capital of Peru?",
        "Who won the Eddington Medal in 1993?",
    ]
    group = twin_groups(["facts", "facts", "facts", "exam"], questions, 0.6)
    assert group[0] == group[1] and len(set(group)) == 3


def test_a_random_policy_is_no_better_than_random():
    rng = np.random.default_rng(3)
    cheap, strong = (rng.integers(0, 2, 4000).astype(float) for _ in range(2))
    sent = rng.random(4000) < 0.5
    ones = np.ones(4000)
    row = against_random(
        np.where(sent, strong, cheap), np.where(sent, 20, 1.0), (cheap, ones), (strong, 20 * ones)
    )
    assert row["better, interval"][0] < 0 < row["better, interval"][1]
    assert row["cost share"] == pytest.approx(0.525, abs=0.02)


def test_task_family():
    assert task_family("mmlu-anatomy") == "mmlu"
    assert task_family("grade-school-math") == "gsm8k"


def test_trained_router_loads_and_a_missing_opinion_raises_risk(trained):
    assert trained.before(CHOICE, "0.4").action in {"strong", "cheap", "check"}
    same = trained.after(CHOICE, "Answer: B", "Answer: B", "0.4")
    missing = trained.after(CHOICE, "Answer: B", None, "0.4")
    assert missing.score > same.score


def test_free_text_needs_no_second_opinion():
    """Two free texts can't be compared well, so the router of 2025 doesn't pay for a second one."""
    question = "Who received the medal in 2010?"
    new, old = (Router.load(ROOT / "models" / year) for year in ("2025", "2023"))
    assert new.asks_second(CHOICE) and not new.asks_second(question) and old.asks_second(question)
    decision = new.after(question, "Ada Lovelace", None, "0.4")
    assert decision == new.after(question, "Ada Lovelace", "Alan Turing", "0.4")
    assert "judged by the cheap answer" in decision.reason


def test_the_new_router_compares_only_the_marked_answers():
    """Long replies of today's models differ in every word but the last line."""
    router = Router.load(ROOT / "models" / "2025")
    first, other = "Heat flows into it.\n\nAnswer: B", "By the second law it grows.\n**Answer: $B**"
    decision = router.after(CHOICE, first, other, "0.4")
    assert "both cheap answers agree" in decision.reason
    differ = router.after(CHOICE, first, other.replace("B", "C"), "0.4")
    assert "cheap answers differ" in differ.reason and decision.score < differ.score
    assert "missing" in router.after(CHOICE, first, None, "0.4").reason


@pytest.mark.parametrize("year, cheapest", [("2023", "0.5"), ("2025", "0.6")])
def test_plans_follow_the_price_gap(year, cheapest):
    """With a small gap the cheapest plan decides from the question alone."""
    router = Router.load(ROOT / "models" / year)
    main = router.plans
    assert router.use_price_gap(40) is None and router.plans is main
    assert router.use_price_gap(2.4) == "2"
    assert min(router.plans, key=float) == cheapest  # the cheap model alone already costs half
    for prompt in ("What is 2 + 2?", "Prove that there are infinitely many primes. " * 20):
        assert router.before(prompt, cheapest).action != "check"
    assert router.use_price_gap(1) == "2"  # below every fitted gap: the smallest one
