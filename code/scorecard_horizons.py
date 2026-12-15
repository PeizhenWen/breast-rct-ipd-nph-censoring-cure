"""Read the time point for each observed benefit directly from the frozen scorecard."""
import json
import math
import re
from pathlib import Path


def trial_years(trials):
    raw = Path(__file__).resolve().parents[1] / "01_raw_data/enriched/esmo_mcbs_v2_scorecards_official.json"
    cards = json.loads(raw.read_text(encoding="utf-8"))
    years = {}
    for t in trials:
        if not t["rct_nnt"] or not math.isfinite(t["rct_nnt"]):
            continue
        card, = [c for c in cards if c.get("nct") == t["nctId"] and c.get("trialName") == t["trialName"]]
        gain = (card.get("dfsGain") or card["efsGain"]).split(";")[0]
        yr = int(re.search(r"(\d+)-year", gain)[1])
        pct = float(re.search(r"([\d.]+)%", gain)[1])
        assert abs(100 / pct - t["rct_nnt"]) < 1e-7
        years[t["trialName"]] = yr
    return years
