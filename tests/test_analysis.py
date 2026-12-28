import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from src import analysis as A, config, data as D


@pytest.fixture(scope="module")
def panel():
    D.download()
    return D.load_panel()[0]


def test_trend_recovers_known_growth():
    assert A.trend(100 * np.exp(0.03 * np.arange(20))) == pytest.approx(0.03)


def test_trend_refuses_missing_years():
    assert np.isnan(A.trend([1, np.nan, 2]))


@pytest.mark.parametrize("g,e,want", [(0.02, -0.01, "absolute"), (0.02, 0.01, "relative"), (0.02, 0.03, "coupled"),
                                      (-0.01, -0.02, "shrinking"), (0.02, np.nan, "nodata")])
def test_status(g, e, want):
    assert A.status(g, e) == want


def test_panel_is_balanced_and_positive(panel):
    assert panel.groupby("iso_code").size().unique().tolist() == [config.LAST_YEAR - config.FIRST_YEAR + 1]
    assert (panel[["gdp", "co2", "population"]] > 0).all().all()


def test_lmdi_parts_add_up(panel):
    k = A.decompose(panel)
    np.testing.assert_allclose(k[A.KAYA].sum(axis=1), k.end - k.start, atol=1e-8)


def test_within_estimator_matches_dummy_regression(panel):
    d = A.add_logs(panel)
    d = d[d.year.between(2000, 2010) & d.iso_code.isin(d.iso_code.unique()[:25])]
    ours = A.two_way(d, "dle", ["dly"])[1][0]["b"]
    dummies = smf.ols("dle ~ dly + C(iso_code) + C(year)", d).fit().params["dly"]
    assert ours == pytest.approx(dummies, rel=1e-8)


def test_two_way_recovers_simulated_elasticity():
    rng = np.random.default_rng(1)
    ix = pd.MultiIndex.from_product([range(80), range(30)], names=["iso_code", "year"])
    d = pd.DataFrame(index=ix).reset_index()
    d["x"] = rng.normal(size=len(d)) + d.iso_code * 0.1
    d["y"] = 0.6 * d.x + d.iso_code * 0.3 - d.year * 0.2 + rng.normal(scale=0.2, size=len(d))
    r = A.two_way(d, "y", ["x"])[1][0]
    assert r["lo"] < 0.6 < r["hi"] and r["b"] == pytest.approx(0.6, abs=0.02)
