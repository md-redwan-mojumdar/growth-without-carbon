# Growth without carbon

Can countries grow their economies while cutting CO₂? This project answers that with a reproducible pipeline, panel regressions and an interactive page.

**Live page:** https://mdredwanmojumdar-wq.github.io/growth-without-carbon/

The live page is a copy of `site/` in the [portfolio repository](https://github.com/mdredwanmojumdar-wq/mdredwanmojumdar-wq.github.io/tree/main/growth-without-carbon). After changing `site/`, copy it there too.

## Findings (2000 to 2022)

- **26 of 113** countries with trade-adjusted data grew GDP while CO₂ fell both inside their borders and in what they consume. For 20 of them, both declines are statistically clear at the 95% level.
- Seven more cut emissions at home, but not once imports are counted.
- Among the 26, using less energy per dollar of GDP removed about three times as much CO₂ as cleaner fuels did.
- Year to year, 1% faster growth in GDP per person still goes with about 0.5% faster growth in CO₂ per person (95% interval 0.39 to 0.66), at every income level.
- At its current pace, the typical country among the 26 needs about 48 years to halve its emissions.
- The count stays between 17 and 33 across 14 alternative periods.

## Run it

```bash
pip install -r requirements.txt
```
```bash
python run.py
```
```bash
python -m pytest
```
```bash
python -m http.server 8000 --directory site
```

The first run downloads about 15 MB. Open http://localhost:8000 after the last command. Add `--refresh` to `run.py` to download the data again; the written findings on the page are fixed text, so check them against `output/summary.json` afterwards.

## Layout

| Path | What it holds |
|---|---|
| `src/config.py` | Every analytical choice, such as years and exclusions |
| `src/data.py` | Download, cleaning and checks |
| `src/analysis.py` | Classification, regressions and decomposition |
| `output/` | Result tables and `summary.json` |
| `site/` | The interactive page; `model.js` repeats the classification in the browser |
| `tests/` | Checks on the methods, and that Python and the browser agree |

## Methods

- **Classification.** Growth is the slope of log GDP or log CO₂ on year, using every year in the period. Decoupled means GDP is rising and CO₂ is falling.
- **Regression.** First differences of log CO₂ and log GDP per person, with country and year effects and standard errors clustered by country.
- **Income curve.** Log CO₂ per person on log income and its square, with a delta-method interval for the turning point.
- **Drivers.** Kaya identity (population, income, energy intensity, carbon intensity) split with LMDI.

## Limits

- Results are associations, not causal effects. The income curve is estimated in levels, where trending data can overstate precision.
- Kuwait is left out of the regressions. Its 1991 oil-well fires alone move the pooled estimate from 0.52 to 0.19. Both versions are reported.
- GDP ends in 2022. Consumption emissions are modelled and missing for 38 of the 151 countries.
- Land use, other greenhouse gases, and international aviation and shipping are not included.

## Source

[Our World in Data CO₂ dataset](https://github.com/owid/co2-data), drawing on the Global Carbon Budget and the Maddison Project Database 2023.
