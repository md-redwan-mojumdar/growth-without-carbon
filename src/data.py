"""Download, clean and validate the country-year panel."""
import urllib.request

import pandas as pd

from . import config as C

COLS = ["gdp", "population", "co2", "consumption_co2", "primary_energy_consumption"]


def download(force=False):
    if force or not C.RAW.exists():
        C.RAW.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(C.SOURCE_URL, C.RAW)


def load_panel():
    """Balanced panel: real countries, population of at least 1m, GDP and CO2 in every year."""
    d = pd.read_csv(C.RAW, usecols=["country", "year", "iso_code", *COLS])
    d = d[d.iso_code.str.len().eq(3) & d.year.between(C.FIRST_YEAR, C.LAST_YEAR)]
    last = d[d.year == C.LAST_YEAR].set_index("iso_code")
    big = last.index[last.population >= C.MIN_POPULATION]
    n_years = C.LAST_YEAR - C.FIRST_YEAR + 1
    good = d[(d.gdp > 0) & (d.co2 > 0) & (d.population > 0)].groupby("iso_code").size()
    keep = big.intersection(good.index[good == n_years])
    p = d[d.iso_code.isin(keep)].sort_values(["iso_code", "year"]).reset_index(drop=True)
    # Zero means "not recorded" for energy and is impossible for a consumption footprint in logs.
    for c in ["consumption_co2", "primary_energy_consumption"]:
        p[c] = p[c].where(p[c] > 0)
    assert not p.duplicated(["iso_code", "year"]).any()
    assert len(p) == len(keep) * n_years
    coverage = {
        "countries": len(keep),
        "co2_share": float(last.co2.reindex(keep).sum() / last.co2.sum()),
        "population_share": float(last.population.reindex(keep).sum() / last.population.sum()),
        "excluded_large": sorted(last.country.reindex(big.difference(keep))),
    }
    return p, coverage
