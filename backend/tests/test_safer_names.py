"""evaluation/safer_names.py: the plain chord when Wavo is only sure of that. Measured only; the app doesn't use it."""
from pathlib import Path

import pytest

pytest.importorskip("mir_eval")
from evaluation import compare_engines as X, safer_names as N  # noqa: E402


def part(kind, name, plain, start=0.0, end=4.0, root=0):
    return {"start": start, "end": end, "root": root, "kind": kind, "name": name, "plain": plain}


@pytest.mark.parametrize("p,want", [
    (part(3, .8, .9), ("full", "Cmaj7")), (part(3, .5, .9), ("simplified", "C")), (part(4, .5, .9, root=9), ("simplified", "Am")),
    (part(3, .3, .5), ("?", "?")), (part(0, .5, .9), ("full", "C")), (part(6, .8, None), ("full", "Csus4")), (part(6, .5, None), ("?", "?"))])
def test_the_rule(p, want):
    assert N.shown(p, .7) == want


def test_today_nothing_is_simplified():
    assert N.shown(part(3, .49, .99), None) == ("?", "?") and N.shown(part(3, .5, .99), None) == ("full", "Cmaj7")


def test_the_second_rule_never_hides_a_name_that_is_shown_today():
    for name in (.5, .6, .9):
        assert N.shown(part(3, name, .95), .9, N.NOW) == N.shown(part(3, name, .95), None) == ("full", "Cmaj7")
    assert N.shown(part(3, .4, .95), .9, N.NOW) == ("simplified", "C") and N.shown(part(3, .4, .8), .9, N.NOW) == ("?", "?")


def test_a_simplified_name_is_never_a_right_maj7():
    labels = {"03_X": {"all": [(0.0, 4.0, "C:maj7")]}}
    t = N.tally([{"id": "03_X", "parts": [part(3, .5, .9)]}], labels, "all", .7)
    assert (t["simplified"], t["sevenths_plain"], t["sevenths_named"], t["extra_right"], t["mm_right"]) == (4, 4, 0, 0, 4) and t["hidden_right"] == 4
    t = N.tally([{"id": "03_X", "parts": [part(3, .8, .9)]}], labels, "all", .7)
    assert (t["full"], t["sevenths_named"], t["extra_right"]) == (4, 4, 4)


def test_everything_adds_up_to_the_labelled_time():
    labels = {"03_X": {"all": [(0.0, 5.0, "C:maj7"), (5.0, 10.0, "G:7")]}}
    ps = [part(3, .8, .9, 0, 3), part(3, .5, .9, 3, 5), part(2, .2, .3, 5, 8, root=7)]
    t = N.tally([{"id": "03_X", "parts": ps}], labels, "all", .7)
    assert t["full"] + t["simplified"] + t["?"] + t["none"] == pytest.approx(t["total"]) == pytest.approx(10)
    assert t["sevenths_named"] == 3 and t["sevenths_plain"] == 2


def test_the_limit_is_the_lowest_that_keeps_95_percent_right():
    rows, labels = [], {}
    for i in range(100):  # sure at .8: always right; at .6: right half the time
        sure = .8 if i % 2 else .6
        rows.append({"id": f"03_{i}", "parts": [part(0, sure, sure)]})
        labels[f"03_{i}"] = {"all": [(0.0, 4.0, "C:maj" if i % 2 or i % 4 else "G:maj")]}
    assert N.find_limit(rows, labels, "all") == pytest.approx(.61)


def test_players_wavo_learned_from_are_refused():
    with pytest.raises(ValueError):
        N.report([{"id": "02_X", "parts": []}], {})
    assert not set(N.PLAYERS) & set(X.TRAINED_ON["wavo"])


def test_the_app_does_not_use_it():
    code = "".join(p.read_text(encoding="utf-8") for f in ("services", "routes") for p in (Path(X.BACKEND_DIR) / f).rglob("*.py"))
    assert "safer_names" not in code
    from services.analysis_engine import LOW_CONFIDENCE
    assert LOW_CONFIDENCE == N.NOW
