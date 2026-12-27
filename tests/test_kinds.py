import pytest

from llm_router.bundle import Router
from llm_router.config import ROOT
from llm_router.kinds import Kinds

CODE = "You are given an array of n integers. Print the sum. Input: the first line contains n."


@pytest.fixture
def router():
    return Router.load(ROOT / "models" / "2025")


def test_code_goes_to_the_strong_model_only_when_asked(router):
    plan = min(router.plans, key=float)
    usual = router.before(CODE, plan)
    router.send_always({"code"})
    sent = router.before(CODE, plan)
    assert usual.action != "strong"
    assert sent.action == "strong" and "code questions" in sent.reason
    fact = "In what year was the chemist awarded the medal?"
    assert "always" not in router.before(fact, plan).reason


def test_an_unknown_kind_is_an_error(router):
    with pytest.raises(ValueError, match="poems"):
        router.send_always({"poems"})


def test_saved_numbers_guess_the_same(tmp_path):
    texts = {"code": "print the sum of the list", "other": "who won the race in 1920"}
    texts["expert"] = "prove that this manifold is compact"
    names = [name for name in texts for _ in range(5)]
    kinds = Kinds.fit([texts[name] for name in names], names, seed=0)
    kinds.save(tmp_path / "kinds.json")
    loaded = Kinds.load(tmp_path / "kinds.json")
    for question in ("print the list", "who won"):
        assert loaded.guess(question) == kinds.guess(question)
    assert loaded.guess("print the list") == "code" and loaded.guess("who won") == "other"
