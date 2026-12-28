"""Every analytical choice lives here, so it can be seen and changed in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "owid-co2-data.csv"
OUT = ROOT / "output"
SITE = ROOT / "site"
SOURCE_URL = "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv"

FIRST_YEAR, LAST_YEAR = 1990, 2022  # GDP (Maddison Project) stops in 2022
BASE_START, BASE_END = 2000, 2022   # headline window
MIN_POPULATION = 1_000_000          # in LAST_YEAR

# Kuwait's 1991 oil-well fires multiplied its recorded CO2 almost 13-fold while GDP collapsed.
# That is not economic activity, and this one country moves the pooled elasticity from 0.52 to 0.19.
# It stays in the classification; both regression results are reported.
REGRESSION_EXCLUDE = ["KWT"]
