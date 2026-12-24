"""The joint verdict of E7 step 1b (docs/understanding-plan.md, section 9) on made-up totals."""

import numpy as np
import pytest

from experiments.understanding import together
from experiments.understanding_real import judge

NAMES = [f"d{i}" for i in range(20)]


def made_up(gain, days=8):
    """Total times by city, district and day; `gain[city]` is what the truth saves there."""
    rng = np.random.default_rng(3)
    out = {}
    for c, g in gain.items():
        usual = rng.uniform(400, 600, (len(NAMES), days))
        out[c] = {"nothing": 1.2 * usual, "reflex": 1.05 * usual, "usual belief": usual, "truth": (1 - np.asarray(g)) * usual}
    return out


def test_the_same_gain_everywhere_is_found_exactly_and_passes():
    v = together(made_up(dict.fromkeys("ABCD", 0.1)), NAMES, dict.fromkeys("ABCD", True))
    assert v["pass"]
    assert v["truth against usual belief"][0] == pytest.approx(-0.1)
    assert v["truth against usual belief"][1] == pytest.approx([-0.1, -0.1])
    assert v["truth against nothing"][0] == pytest.approx(0.9 / 1.2 - 1)


def test_no_gain_does_not_pass():
    v = together(made_up(dict.fromkeys("ABCD", 0.0)), NAMES, dict.fromkeys("ABCD", True))
    assert not (v["pass"] or v["Q1"] or v["Q2"] or v["Q4"])


def test_a_gain_from_one_city_alone_fails_q4_and_names_it():
    v = together(made_up({"A": 0.3, "B": -0.01, "C": -0.01, "D": -0.01}), NAMES, dict.fromkeys("ABCD", True))
    assert v["Q1"] and v["Q2"] and not v["Q4"] and not v["pass"]
    assert v["least gain with one city left out"] == ("A", pytest.approx(0.01))


def test_a_gain_from_one_district_alone_fails_q4_and_names_it():
    only = np.where(np.arange(len(NAMES)) == 7, 0.9, -0.001)[:, None]
    v = together(made_up(dict.fromkeys("ABCD", only)), NAMES, dict.fromkeys("ABCD", True))
    assert v["Q1"] and not v["Q4"] and v["least gain with one district left out"][0] == "d7"


def test_a_city_whose_truth_was_not_true_is_left_out():
    x = made_up({"A": 0.9, "B": 0.1, "C": 0.1, "D": 0.1})
    v = together(x, NAMES, {"A": False, "B": True, "C": True, "D": True})
    assert v["cities"] == ["B", "C", "D"] and v["truth against usual belief"][0] == pytest.approx(-0.1)
    assert together(x, NAMES, {"A": False, "B": False, "C": True, "D": True})["pass"] is None


def rows(gain, districts=20, days=6):
    """Made-up totals: the truth saves `gain[city]`; every third day is missing in city B."""
    rng, out = np.random.default_rng(4), []
    for d in range(districts):
        for q in range(days):
            u = rng.uniform(300, 900)
            for c, g in gain.items():
                if c == "B" and q % 3 == 0:
                    continue
                for k, J in (("nothing", 1.3 * u), ("reflex", 1.1 * u), ("usual belief", u), ("truth", (1 - g) * u)):
                    out.append({"city": c, "district": f"d{d}", "day": 100 * d + q, "controller": k, "J": J, "foreseen_told": 1.01 * J, "foreseen_usual": 1.2 * J})
    return out


def test_near_a_jam_the_same_gain_everywhere_is_found_exactly():
    v = judge(rows(dict.fromkeys("ABCD", 0.1)), draws=300)
    assert v["pass"] and v["days"] == 20 * (3 * 6 + 4)
    assert v["truth against usual belief"][0] == pytest.approx(-0.1)
    assert v["truth against usual belief"][1] == pytest.approx([-0.1, -0.1])
    assert v["truth against reflex"][0] == pytest.approx(0.9 / 1.1 - 1)


def test_near_a_jam_one_city_cannot_carry_the_verdict():
    v = judge(rows({"A": 0.4, "B": -0.01, "C": -0.01, "D": -0.01}), draws=300)
    assert v["Q1"] and v["Q2"] and not v["Q4"] and not v["pass"]
    assert v["least gain with one city left out"] == ["A", pytest.approx(0.01)]


def test_near_a_jam_a_city_with_a_false_truth_is_left_out():
    bad = [{**r, "foreseen_told": 1.05 * r["J"]} if r["city"] == "A" and "foreseen_told" in r else r for r in rows(dict.fromkeys("ABCD", 0.1))]
    v = judge(bad, draws=100)
    assert v["cities"] == ["B", "C", "D"] and not v["told"]["A"]["true"]
