"""Risk-coverage, AURC and Spearman rho."""

import numpy as np
import pytest

from src.eval.risk_coverage import risk_coverage, spearman_rho


def test_by_hand() -> None:
    # Most confident first: Dice 1.0, 0.5, 0.0 -> risks 0, 0.25, 0.5 -> AURC 0.25.
    u = np.array([0.3, 0.1, 0.2])
    d = np.array([0.0, 1.0, 0.5])
    rc = risk_coverage(u, d)
    assert rc.coverage.tolist() == pytest.approx([1 / 3, 2 / 3, 1.0])
    assert rc.risk.tolist() == pytest.approx([0.0, 0.25, 0.5])
    assert rc.aurc == pytest.approx(0.25)


def test_perfect_ranking_reaches_oracle() -> None:
    """Uncertainty that ranks images exactly by Dice gives the lowest possible AURC."""
    rng = np.random.default_rng(0)
    d = rng.random(200)
    rc = risk_coverage(1 - d, d)
    assert rc.aurc == pytest.approx(rc.oracle_aurc)
    assert rc.e_aurc == pytest.approx(0.0)
    # And any other ranking is no better.
    assert risk_coverage(rng.random(200), d).aurc >= rc.aurc


def test_worst_ranking_is_worse_than_random() -> None:
    rng = np.random.default_rng(1)
    d = rng.random(500)
    worst = risk_coverage(d, d).aurc            # most confident = lowest Dice
    random_ = risk_coverage(rng.random(500), d).aurc
    best = risk_coverage(-d, d).aurc
    assert best < random_ < worst


def test_full_coverage_risk_is_one_minus_mean_dice() -> None:
    rng = np.random.default_rng(2)
    d = rng.random(50)
    assert risk_coverage(rng.random(50), d).risk[-1] == pytest.approx(1 - d.mean())


def test_ties_do_not_depend_on_input_order() -> None:
    u = np.array([0.5, 0.5, 0.1])
    d = np.array([1.0, 0.0, 1.0])
    a = risk_coverage(u, d)
    b = risk_coverage(u[[1, 0, 2]], d[[1, 0, 2]])
    assert a.aurc == pytest.approx(b.aurc)
    # Tied pair enters together with mean Dice 0.5: risks 0, 0.25, 1/3.
    assert a.risk.tolist() == pytest.approx([0.0, 0.25, 1 / 3])


def test_spearman() -> None:
    d = np.linspace(0, 1, 30)
    assert spearman_rho(1 - d, d) == pytest.approx(-1.0)   # useful uncertainty
    assert spearman_rho(d, d) == pytest.approx(1.0)
    assert np.isnan(spearman_rho(np.ones(30), d))           # constant uncertainty


def test_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        risk_coverage(np.array([0.1, 0.2]), np.array([0.5]))
    with pytest.raises(ValueError):
        risk_coverage(np.array([np.nan]), np.array([0.5]))
