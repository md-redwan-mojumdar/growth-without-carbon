"""The browser model and the Python model must agree for every country."""
import json
import shutil
import subprocess

import pytest

from src import analysis as A, config as C, data as D

JS = """
const M=require('./model.js'),p=require('./panel.json'),[s,e]=process.argv.slice(1).map(Number);
console.log(JSON.stringify({k:M.classify(p,s,e),d:p.map(c=>[c.iso,M.lmdi(c,s,e)])}))
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
@pytest.mark.parametrize("start,end", [(2000, 2022), (1990, 2019), (2010, 2020)])
def test_js_matches_python(start, end):
    out = json.loads(subprocess.run(["node", "-e", JS, str(start), str(end)], cwd=C.SITE,
                                    capture_output=True, text=True, check=True).stdout)
    p = D.load_panel()[0]
    py = A.classify(p, start, end).set_index("iso")
    assert len(out["k"]) == len(py)
    for r in out["k"]:
        q = py.loc[r["iso"]]
        assert (r["status"], r["statusCons"]) == (q.status, q.status_cons), r["name"]
        assert r["gdp"] == pytest.approx(q.gdp, abs=1e-6) and r["co2"] == pytest.approx(q.co2, abs=1e-6)
    kaya = A.decompose(p, start, end).set_index("iso")
    js = {i: v for i, v in out["d"] if v}
    assert set(js) == set(kaya.index)
    for iso, v in js.items():
        for k in A.KAYA:
            assert v[k] == pytest.approx(kaya.loc[iso, k], abs=max(0.01, 1e-4 * kaya.loc[iso, "end"]))
