"""Rebuild every result: python run.py [--refresh]"""
import json
import sys

import numpy as np

from src import analysis as A, config as C, data as D


def main():
    D.download(force="--refresh" in sys.argv)
    p, coverage = D.load_panel()
    base = A.classify(p, ci=True)
    sens, elas, ekc, kaya = A.sensitivity(p), A.elasticities(p), A.kuznets(p), A.decompose(p)

    C.OUT.mkdir(exist_ok=True)
    base.sort_values("co2").to_csv(C.OUT / "classification.csv", index=False)
    sens.to_csv(C.OUT / "sensitivity.csv", index=False)
    elas.to_csv(C.OUT / "elasticities.csv", index=False)
    kaya.to_csv(C.OUT / "kaya.csv", index=False)

    groups = A.income_groups(A.add_logs(p))
    has = base[base.cons.notna()]
    both = has[(has.status == "absolute") & (has.status_cons == "absolute")]
    clear = both[(both.co2_hi < 0) & (both.cons_hi < 0)]
    kb = kaya[kaya.iso.isin(both.iso)]
    summary = dict(
        coverage=coverage, window=[C.BASE_START, C.BASE_END],
        counts=base.status.value_counts().to_dict(), n=len(base),
        n_cons=len(has), absolute_with_cons=int((has.status == "absolute").sum()), both=len(both),
        clear=len(clear), clear_list=clear.country.tolist(), both_list=both.country.tolist(),
        lost_to_trade=has[(has.status == "absolute") & (has.status_cons != "absolute")].country.tolist(),
        both_share_co2=float(both.co2_end.sum() / base.co2_end.sum()),
        median_decline=float(both.co2.median()), median_decline_cons=float(both.cons.median()),
        income_of_both=groups.reindex(both.iso).value_counts().to_dict(),
        kaya_both={k: float(kb[k].sum()) for k in ["start", "end", *A.KAYA]}, kaya_both_n=len(kb),
        ekc=ekc, elasticities=elas.to_dict("records"), sensitivity=sens.to_dict("records"),
    )
    (C.OUT / "summary.json").write_text(json.dumps(summary, indent=1))

    # One record per line keeps the file readable in a diff.
    years = list(range(C.FIRST_YEAR, C.LAST_YEAR + 1))
    sig = lambda s: [None if not np.isfinite(v) else float(f"{v:.6g}") for v in s]
    recs = [dict(iso=i, name=d.country.iloc[0], group=str(groups[i]), gdp=sig(d.gdp / 1e9), pop=sig(d.population / 1e6),
                 co2=sig(d.co2), cons=sig(d.consumption_co2), energy=sig(d.primary_energy_consumption))
            for i, d in p.groupby("iso_code")]
    assert all(len(r["gdp"]) == len(years) for r in recs)
    (C.SITE / "panel.json").write_text("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in recs) + "\n]\n")
    (C.SITE / "summary.json").write_text(json.dumps([summary], separators=(",", ":")))
    print(f"{coverage['countries']} countries; {len(both)} of {len(has)} decoupled on both measures")


if __name__ == "__main__":
    main()
