import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from volforecast import gbt
from volforecast.pipeline import EMBARGO, walk_forward

SMALL = {"num_leaves": 8, "min_data_in_leaf": 20, "max_trees": 300, "early_stopping": 20}


def panel(n_weeks: int = 200, n_tickers: int = 12, seed: int = 0) -> pd.DataFrame:
    """Stock-weeks with a HAR effect, a VIX effect and an earnings bump only for volatile stocks.

    The interaction is what a linear HAR cannot fit and a tree can.
    """
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2010-01-01", periods=n_weeks, freq="W-FRI")
    vix = pd.Series(20 + 5 * np.sin(np.arange(n_weeks) / 10), index=weeks)
    rows = []
    for i in range(n_tickers):
        level = -7 + 0.2 * i
        har_w = level + rng.normal(0, 0.5, n_weeks)
        earnings = (np.arange(n_weeks) + i) % 13 == 0
        target = (
            level
            + 0.5 * (har_w - level)
            + 0.03 * (vix.to_numpy() - 20)
            + 0.8 * earnings * (level > -6)
            + rng.normal(0, 0.2, n_weeks)
        )
        rows.append(pd.DataFrame({
            "ticker": f"T{i:02d}", "week": weeks, "har_d": har_w + rng.normal(0, 0.3, n_weeks),
            "har_w": har_w, "har_m": level + rng.normal(0, 0.2, n_weeks),
            "VIXCLS": vix.to_numpy(), "earnings_next_week": earnings.astype(float),
            "sic2": f"{10 + i % 3}", "target": target,
        }))  # fmt: skip
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    return panel()


def split(t: pd.DataFrame, at: str = "2013-01-01") -> tuple[pd.DataFrame, pd.DataFrame]:
    return t[t["week"] < pd.Timestamp(at)], t[t["week"] >= pd.Timestamp(at)]


def test_qlike_objective_is_the_derivative_of_the_loss():
    y, f, h = np.array([-6.0, -5.0, -7.5]), np.array([-6.2, -4.0, -7.5]), 1e-6
    grad, hess = gbt._qlike_objective(f, type("D", (), {"get_label": lambda _: y})())
    num_grad = (gbt.qlike(y, f + h) - gbt.qlike(y, f - h)) / (2 * h)
    num_hess = (gbt.qlike(y, f + h) - 2 * gbt.qlike(y, f) + gbt.qlike(y, f - h)) / h**2
    np.testing.assert_allclose(grad, num_grad, rtol=1e-5)
    np.testing.assert_allclose(hess, num_hess, rtol=1e-3)


@pytest.mark.parametrize("objective", gbt.OBJECTIVES)
def test_initial_score_is_the_best_constant(objective):
    y = np.random.default_rng(1).normal(-6, 1, 500)
    c = gbt.initial_score(y, objective)
    loss = (lambda f: gbt.qlike(y, f).mean()) if objective == "qlike" else (
        lambda f: ((y - f) ** 2).mean())  # fmt: skip
    assert loss(c) <= min(loss(c - 0.01), loss(c + 0.01))


def test_feature_columns_follow_the_blocks_and_skip_absent_ones(table):
    assert gbt.feature_columns(table.columns) == [
        "har_d", "har_w", "har_m", "VIXCLS", "earnings_next_week", "sic2",
    ]  # fmt: skip
    assert gbt.feature_columns(["har_q", "har_y", "har_w"]) == ["har_w", "har_q", "har_y"]
    assert gbt.feature_columns(table.columns, ["HAR", "industry"]) == [
        "VIXCLS", "earnings_next_week",
    ]  # fmt: skip
    with pytest.raises(ValueError, match="unknown blocks"):
        gbt.feature_columns(table.columns, ["history"])


def test_bad_arguments_raise(table):
    with pytest.raises(ValueError, match="objective"):
        gbt.PooledGBT(objective="mae").fit(table, table["target"])
    with pytest.raises(ValueError, match="no feature"):
        gbt.PooledGBT().fit(table[["week", "target"]], table["target"])


def test_holdout_is_the_last_weeks_with_an_embargo(table):
    m = gbt.PooledGBT(holdout_weeks=10)
    inner, hold = m.holdout(table["week"])
    weeks = table["week"]
    assert weeks[hold].nunique() == 10 and weeks[hold].max() == weeks.max()
    assert (weeks[inner] + EMBARGO < weeks[hold].min()).all()
    assert weeks[~inner & ~hold].nunique() == 1  # the embargoed week fits nothing
    inner, hold = gbt.PooledGBT(holdout_weeks=None).holdout(weeks)
    assert inner.all() and not hold.any()


@pytest.mark.parametrize("objective", gbt.OBJECTIVES)
def test_fit_beats_the_best_constant_out_of_sample(table, objective):
    train, test = split(table)
    m = gbt.PooledGBT(objective=objective, **SMALL).fit(train, train["target"])
    y = test["target"].to_numpy()
    const = gbt.initial_score(train["target"].to_numpy(), objective)
    if objective == "qlike":
        model, best_constant = gbt.qlike(y, m.predict(test)), gbt.qlike(y, np.full_like(y, const))
    else:
        model, best_constant = (y - m.predict(test)) ** 2, (y - const) ** 2
    assert model.mean() < 0.7 * best_constant.mean()


def test_early_stopping_picks_the_trees_and_the_refit_uses_them(table):
    train, _ = split(table)
    fast = SMALL | {"max_trees": 2000, "learning_rate": 0.3}
    m = gbt.PooledGBT(**fast).fit(train, train["target"])
    assert 0 < m.n_trees_ < 2000
    assert m.booster_.current_iteration() == m.n_trees_
    no_holdout = SMALL | {"max_trees": 40, "holdout_weeks": None}
    fixed = gbt.PooledGBT(**no_holdout).fit(train, train["target"])
    assert fixed.n_trees_ == fixed.booster_.current_iteration() == 40


def test_fits_are_deterministic(table):
    train, test = split(table)
    a = gbt.PooledGBT(**SMALL).fit(train, train["target"]).predict(test)
    b = gbt.PooledGBT(**SMALL).fit(train, train["target"]).predict(test)
    np.testing.assert_array_equal(a, b)


def test_missing_values_targets_and_unseen_industries_are_handled(table):
    train, test = split(table)
    train = train.assign(target=train["target"].mask(train.index % 7 == 0))
    m = gbt.PooledGBT(**SMALL).fit(train, train["target"])
    odd = test.assign(sic2=np.where(test.index % 2, "99", None), har_d=np.nan)
    assert np.isfinite(m.predict(odd)).all()


def test_drop_blocks_removes_their_features(table):
    m = gbt.PooledGBT(**SMALL, drop_blocks=("earnings",)).fit(table, table["target"])
    assert "earnings_next_week" not in m.features_
    assert m.booster_.feature_name() == m.features_


def test_qlike_smearing_factor_is_about_one(table):
    train, _ = split(table)
    m = gbt.PooledGBT(objective="qlike", **SMALL).fit(train, train["target"])
    smear = np.mean(np.exp(train["target"] - m.predict(train)))
    assert smear == pytest.approx(1.0, abs=0.02)


def test_walk_forward_refits_a_clone_each_year(table):
    m = gbt.PooledGBT(**SMALL)
    assert clone(m).get_params() == m.get_params()
    fc = walk_forward(m, table, "2012-01-01", "2013-12-31")
    assert set(fc["refit"].dt.year) == {2012, 2013}
    assert np.isfinite(fc[["log_pred", "var_pred"]].to_numpy()).all()
    assert not hasattr(m, "booster_")  # walk_forward fit clones, not the model itself


def test_blocks_argument_replaces_the_default_blocks(table):
    blocks = {"HAR": ["har_d", "har_w", "har_m"], "new": ["VIXCLS"]}
    m = gbt.PooledGBT(**SMALL, blocks=blocks, drop_blocks=("new",)).fit(table, table["target"])
    assert m.features_ == ["har_d", "har_w", "har_m"]
    assert clone(m).blocks == blocks
