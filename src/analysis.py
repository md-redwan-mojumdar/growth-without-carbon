"""Decoupling classification, panel regressions and decomposition."""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from . import config as C


# ---------- 1. Classification ----------
def trend(values):
    """Average annual growth (log points): the OLS slope of ln(value) on year.

    Using every year makes the rate less sensitive to one unusual start or end year.
    """
    y = np.log(np.asarray(values, float))
    if not np.isfinite(y).all():
        return np.nan
    t = np.arange(len(y)) - (len(y) - 1) / 2
    return float(t @ y / (t @ t))


def trend_ci(values, level=0.95):
    """Trend with a Newey-West interval, since annual emissions are autocorrelated."""
    y = np.log(np.asarray(values, float))
    X = sm.add_constant(np.arange(len(y), dtype=float))
    f = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 3}, use_t=True)
    lo, hi = f.conf_int(1 - level)[1]
    return float(lo), float(hi)


def status(g, e):
    if not (np.isfinite(g) and np.isfinite(e)):
        return "nodata"
    if g <= 0:
        return "shrinking"
    if e < 0:
        return "absolute"
    return "relative" if e < g else "coupled"


def classify(p, start=C.BASE_START, end=C.BASE_END, ci=False):
    rows = []
    for iso, d in p[p.year.between(start, end)].groupby("iso_code"):
        g, e, c = trend(d.gdp), trend(d.co2), trend(d.consumption_co2)
        r = dict(iso=iso, country=d.country.iloc[0], gdp=g, co2=e, cons=c,
                 status=status(g, e), status_cons=status(g, c),
                 gdppc_start=d.gdp.iloc[0] / d.population.iloc[0], co2_end=d.co2.iloc[-1])
        if ci:
            r["co2_lo"], r["co2_hi"] = trend_ci(d.co2)
            if np.isfinite(c):
                r["cons_lo"], r["cons_hi"] = trend_ci(d.consumption_co2)
        rows.append(r)
    return pd.DataFrame(rows)


def sensitivity(p):
    """How many countries decouple under other reasonable windows?"""
    out = []
    for start in (1990, 1995, 2000, 2005, 2010):
        for end in (2015, 2019, 2022):
            if end - start < 9:
                continue
            k = classify(p, start, end)
            has = k[k.cons.notna()]
            both = (has.status == "absolute") & (has.status_cons == "absolute")
            out.append(dict(start=start, end=end, n=len(k), absolute=int((k.status == "absolute").sum()),
                            n_cons=len(has), both=int(both.sum())))
    return pd.DataFrame(out)


# ---------- 2. Regressions ----------
def demean(d, cols):
    """Two-way within transformation (exact because the panel is balanced)."""
    x = d[cols]
    return x - x.groupby(d.iso_code).transform("mean") - x.groupby(d.year).transform("mean") + x.mean()


def two_way(d, y, xs):
    """Country and year fixed effects, standard errors clustered by country."""
    assert d.groupby("iso_code").size().nunique() == 1, "panel must be balanced"
    w = demean(d, [y, *xs])
    groups = d.iso_code.astype("category").cat.codes
    f = sm.OLS(w[y], w[xs]).fit(cov_type="cluster", cov_kwds={"groups": groups}, use_t=True)
    ci = f.conf_int()
    return f, [dict(term=x, b=float(f.params[x]), se=float(f.bse[x]), lo=float(ci.loc[x, 0]),
                    hi=float(ci.loc[x, 1]), n=int(f.nobs), countries=int(d.iso_code.nunique())) for x in xs]


def add_logs(p):
    d = p.copy()
    d["ly"] = np.log(d.gdp / d.population)
    d["le"] = np.log(d.co2 / d.population)
    d["lc"] = np.log(d.consumption_co2 / d.population)
    for v in ("ly", "le", "lc"):
        d["d" + v] = d.groupby("iso_code")[v].diff()
    return d


def income_groups(d, year=C.BASE_START):
    base = d[d.year == year].set_index("iso_code").ly
    return pd.qcut(base, 3, labels=["Lower income", "Middle income", "Higher income"])


def elasticities(p):
    """Percent change in CO2 per person that goes with 1% growth in GDP per person."""
    d = add_logs(p)
    d["group"] = d.iso_code.map(income_groups(d))
    full = d[d.year > C.FIRST_YEAR]
    g = full[~full.iso_code.isin(C.REGRESSION_EXCLUDE)]
    consumers = g.groupby("iso_code").dlc.apply(lambda s: s.notna().all())
    gc = g[g.iso_code.isin(consumers.index[consumers])]
    specs = [("All countries", g, "dle"), ("Same, but with Kuwait", full, "dle"), ("1991–2006", g[g.year <= 2006], "dle"),
             ("2007–2022", g[g.year > 2006], "dle")]
    specs += [(k, g[g.group == k], "dle") for k in ["Lower income", "Middle income", "Higher income"]]
    specs += [("Footprint sample, territorial", gc, "dle"), ("Footprint sample, consumption", gc, "dlc")]
    out = []
    for name, s, y in specs:
        out.append({"name": name, **two_way(s, y, ["dly"])[1][0]})
    # Robustness: drop the 1% most extreme income changes (wars, oil shocks, data breaks).
    lim = g.dly.abs().quantile(0.99)
    bad = g[g.dly.abs() > lim].iso_code.unique()
    out.append({"name": "Without crisis countries", **two_way(g[~g.iso_code.isin(bad)], "dle", ["dly"])[1][0]})
    return pd.DataFrame(out)


def kuznets(p):
    """Environmental Kuznets curve in levels, with a delta-method interval for the turning point."""
    d = add_logs(p[~p.iso_code.isin(C.REGRESSION_EXCLUDE)])
    centre = float(d.ly.mean())
    d["x"] = d.ly - centre
    d["x2"] = d.x**2
    f, rows = two_way(d, "le", ["x", "x2"])
    b, c = f.params["x"], f.params["x2"]
    tp = -b / (2 * c)
    grad = np.array([-1 / (2 * c), b / (2 * c**2)])
    se = float(np.sqrt(grad @ f.cov_params().values @ grad))
    return dict(centre=centre, terms=rows, turning_point=float(np.exp(centre + tp)),
                tp_lo=float(np.exp(centre + tp - 1.96 * se)), tp_hi=float(np.exp(centre + tp + 1.96 * se)),
                max_income=float(np.exp(d.ly.max())), share_above=float((d[d.year == C.LAST_YEAR].ly > centre + tp).mean()))


# ---------- 3. Kaya / LMDI decomposition ----------
KAYA = ["population", "affluence", "energy_intensity", "carbon_intensity"]


def lmdi(a, b):
    """Split the change in CO2 between two years into four effects that add up exactly.

    CO2 = population x GDP/person x energy/GDP x CO2/energy
    """
    f = lambda r: np.array([r.population, r.gdp / r.population, r.primary_energy_consumption / r.gdp,
                            r.co2 / r.primary_energy_consumption], float)
    L = a.co2 if np.isclose(a.co2, b.co2, rtol=1e-12) else (b.co2 - a.co2) / np.log(b.co2 / a.co2)
    return dict(zip(KAYA, L * np.log(f(b) / f(a))))


def decompose(p, start=C.BASE_START, end=C.BASE_END):
    a = p[p.year == start].set_index("iso_code")
    b = p[p.year == end].set_index("iso_code")
    rows = []
    for iso in a.index:
        x, y = a.loc[iso], b.loc[iso]
        if pd.isna(x.primary_energy_consumption) or pd.isna(y.primary_energy_consumption):
            continue
        rows.append(dict(iso=iso, country=x.country, start=x.co2, end=y.co2, **lmdi(x, y)))
    return pd.DataFrame(rows)
