#!/usr/bin/env python3
"""
Stage-1 Deterministic Master Statistical Pipeline — Study
Modern Systemic Breast Cancer Phase III RCTs (2018-2026):
  Module 1: Subtype- & Setting-Stratified Surrogate-to-OS Attenuation, R^2_trial, STE, RHR & NNT
  Module 2: Differential Non-Administrative Censoring & Tight-Bounded lambda* Tipping-Point Robustness
  Module 3: Real-World Maller-Zhou Cure-Fraction Gating (SCAN-B & MSK-CHORD) & Efficacy-Effectiveness
            Benchmark with FDA / EMA EPAR / ESMO-MCBS v2.0 Regulatory Triangulation

Python: python3
Zero fabricated numbers. 100% deterministic (seed = 20261211).
"""
import gzip
import hashlib
import json
import math
import re
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from scipy import optimize, stats

warnings.filterwarnings("ignore")

SEED = 20261211
RNG = np.random.default_rng(SEED)

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "_WORK/01_raw_data"
ENRICHED_DIR = RAW_DIR / "enriched"
RES_DIR = BASE_DIR / "_WORK/03_results"
TAB_DIR = BASE_DIR / "_WORK/05_tables"
VER_DIR = BASE_DIR / "_WORK/06_verification"

for d in (RES_DIR, TAB_DIR, VER_DIR):
    d.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def round_half_up(x, ndigits=2):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    factor = 10 ** ndigits
    return math.floor(x * factor + 0.5) / factor


# =============================================================================
# 1. DATA INTEGRITY & SHA-256 LOCK
# =============================================================================
def build_raw_sha256():
    files = sorted([
        p for p in RAW_DIR.rglob("*")
        if p.is_file() and p.name not in ("DATA_MANIFEST.json", "SHA256SUMS.txt", ".DS_Store")
    ])
    out = {}
    for p in files:
        rel = str(p.relative_to(RAW_DIR))
        out[rel] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    (VER_DIR / "raw_data_sha256.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# =============================================================================
# 2. CLASSIFICATION HELPERS (BREAST-CANCER SPECIFIC)
# =============================================================================
NON_SYSTEMIC_TITLE_KW = [
    "hot flash", "vasomotor", "lymphedema", "nausea", "vomiting", "emesis",
    "pegfilgrastim", "filgrastim", "epoetin", "darbepoetin", "anemia", "fatigue",
    "alopecia", "scalp cooling", "dexrazoxane", "chemoprevention",
    "preventing breast cancer", "prevention of breast cancer", "bone mineral",
    "osteoporosis", "skeletal-related", "bone metastases", "zoledronic",
    "clodronate", "ibandronate", "pamidronate", "denosumab", "mucositis",
    "neuropathy", "vaginal", "sexual", "insomnia", "depression", "anxiety",
    "weight loss", "vitamin d", "metformin", "aspirin", "statin",
    "sentinel lymph", "axillary dissection", "whole breast irradiation",
    "partial breast irradiation", "hypofractionated", "proton", "brachytherapy",
    "postmastectomy radiation", "regional nodal irradiation", "mastectomy",
    "breast reconstruction", "surgical", "radiotherapy alone", "radiation therapy",
    "ductal carcinoma in situ", "dcis", "atypical hyperplasia",
    "ketamine", "ketorolac", "duloxetine", "cycloserine", "paravertebral",
    "fluorescence imaging", "neuropathic pain", "post-operative pain",
    "postoperative pain", "brain function", "whole brain", "radiosurgery",
    "hippocampus", "muscle/joint pain", "analges",
]


def is_systemic_breast_rct(study: dict) -> tuple[bool, str]:
    ps = study.get("protocolSection", {})
    conds = " ".join(ps.get("conditionsModule", {}).get("conditions", [])).lower()
    if "breast" not in conds:
        return False, "non_breast_condition"
    design = ps.get("designModule", {}).get("designInfo", {})
    if design.get("allocation") != "RANDOMIZED":
        return False, "non_randomized"
    intrs = ps.get("armsInterventionsModule", {}).get("interventions", [])
    itypes = {a.get("type", "") for a in intrs}
    if not (itypes & {"DRUG", "BIOLOGICAL"}):
        return False, "no_drug_or_biologic"
    title = (
        ps.get("identificationModule", {}).get("briefTitle", "") + " " +
        ps.get("identificationModule", {}).get("officialTitle", "")
    ).lower()
    if any(k in title for k in NON_SYSTEMIC_TITLE_KW):
        return False, "supportive_surgical_radiotherapy_prevention"
    return True, "included"


def classify_subtype_ctgov(study: dict) -> str:
    ps = study.get("protocolSection", {})
    title = (
        ps.get("identificationModule", {}).get("briefTitle", "") + " " +
        ps.get("identificationModule", {}).get("officialTitle", "")
    ).lower()
    conds = " ".join(ps.get("conditionsModule", {}).get("conditions", [])).lower()
    intrs = " ".join(a.get("name", "") for a in ps.get("armsInterventionsModule", {}).get("interventions", [])).lower()
    elig = ps.get("eligibilityModule", {}).get("eligibilityCriteria", "")[:1500].lower()

    if any(k in title + " " + conds for k in ["triple negative", "triple-negative", "tnbc", "er-/pr-/her2-"]):
        return "TNBC"
    if any(k in title + " " + conds for k in ["her2-positive", "her2 positive", "her2+", "her2/neu positive", "her2/neu-positive", "her2/neu overexpress", "erbb2-positive", "erbb2 positive", "her2-overexpressing", "her2 overexpressing"]):
        return "HER2+"
    if "her2-low" in title or "her2 low" in title:
        return "HR+/HER2-"
    if any(k in title for k in ["hr+", "hr-positive", "hormone receptor-positive", "hormone receptor positive", "er+", "er-positive", "estrogen receptor-positive", "estrogen receptor positive", "luminal"]):
        if not any(k in title for k in ["her2-positive", "her2 positive", "her2+"]):
            return "HR+/HER2-"
    if any(k in title for k in ["brca", "germline brca"]) and ("her2-negative" in title or "her2 negative" in title):
        return "HER2- (gBRCA)"
    if any(k in title for k in ["endocrine", "aromatase", "fulvestrant", "tamoxifen", "letrozole", "anastrozole", "exemestane", "palbociclib", "ribociclib", "abemaciclib", "alpelisib", "capivasertib", "inavolisib", "elacestrant", "imlunestrant", "camizestrant", "everolimus"]):
        if not any(k in title for k in ["her2-positive", "her2 positive", "her2+"]):
            return "HR+/HER2-"
    if any(k in intrs for k in ["trastuzumab", "pertuzumab", "lapatinib", "neratinib", "tucatinib", "margetuximab", "pyrotinib", "kadcyla", "herceptin", "syd985"]) and not any(k in title for k in ["her2-negative", "her2 negative", "her2-low", "her2 low"]):
        return "HER2+"
    if any(k in intrs for k in ["palbociclib", "ribociclib", "abemaciclib", "alpelisib", "capivasertib", "inavolisib", "elacestrant", "imlunestrant", "fulvestrant", "letrozole", "anastrozole", "exemestane", "tamoxifen", "everolimus"]):
        return "HR+/HER2-"
    if any(k in elig for k in ["triple-negative", "triple negative", "tnbc"]):
        return "TNBC"
    return "Mixed/Unselected"


def classify_setting_ctgov(study: dict) -> str:
    """Early vs metastatic. 'Non-metastatic' contains the substring 'metastatic' and must be stripped first."""
    ps = study.get("protocolSection", {})
    title = (
        ps.get("identificationModule", {}).get("briefTitle", "") + " " +
        ps.get("identificationModule", {}).get("officialTitle", "")
    ).lower()
    title_clean = (
        title.replace("non-metastatic", " earlystage ")
        .replace("non metastatic", " earlystage ")
        .replace("nonmetastatic", " earlystage ")
    )
    metastatic_kw = [
        "metastatic", "stage iv", "unresectable", "inoperable",
        "first-line", "1st line", "second-line", "2nd line", "refractory", "relapsed",
    ]
    early_kw = [
        "neoadjuvant", "preoperative", "adjuvant", "early breast", "early-stage",
        "early stage", "operable", "resectable", "high-risk early", "residual invasive",
        "node-negative", "node negative", "node-positive", "node positive",
        "earlystage", "stage i ", "stage ii", "stage iii", "primary breast",
        "after surgery", "undergone surgery", "following surgery", "postoperative",
        "post-operative",
    ]
    has_met = any(k in title_clean for k in metastatic_kw)
    if "advanced" in title_clean and "locally advanced" not in title_clean:
        has_met = True
    if "locally advanced" in title_clean and "metastatic" in title_clean:
        has_met = True
    has_early = any(k in title_clean for k in early_kw) or (
        "locally advanced" in title_clean and "metastatic" not in title_clean
    )
    if has_met and any(k in title_clean for k in ["metastatic", "stage iv"]):
        return "Metastatic"
    if has_early and not has_met:
        return "Early"
    if has_met and not has_early:
        return "Metastatic"
    if has_early and has_met:
        return "Metastatic"
    return "Unspecified"


def classify_drug_class(text: str) -> str:
    t = (text or "").lower()
    if any(k in t for k in ["deruxtecan", "govitecan", "emtansine", "duocarmazine", "syd985", "t-dm1", "t-dxd", "dato-dxd", "sacituzumab", "datopotamab", "enfortumab"]):
        return "ADC"
    if any(k in t for k in ["palbociclib", "ribociclib", "abemaciclib", "lee011", "pd-0332991", "dalpiciclib", "lerociclib"]):
        return "CDK4/6i"
    if any(k in t for k in ["pembrolizumab", "atezolizumab", "nivolumab", "durvalumab", "avelumab", "toripalimab", "camrelizumab", "tislelizumab"]):
        return "ICI"
    if any(k in t for k in ["alpelisib", "capivasertib", "inavolisib", "gedatolisib", "ipatasertib", "everolimus", "buparlisib", "taselisib", "elacestrant", "imlunestrant", "camizestrant", "vepdegestrant", "giredestrant", "fulvestrant", "letrozole", "anastrozole", "exemestane", "tamoxifen"]):
        return "PI3K/AKT/SERD/ET"
    if any(k in t for k in ["olaparib", "talazoparib", "veliparib", "niraparib", "rucaparib"]):
        return "PARPi"
    if any(k in t for k in ["trastuzumab", "pertuzumab", "tucatinib", "neratinib", "lapatinib", "margetuximab", "pyrotinib", "afatinib"]):
        return "HER2-Targeted"
    return "Cytotoxic/Other"


def classify_subtype_esmo(r: dict) -> str:
    txt = " ".join([
        str(r.get("tumourBiomarker") or ""),
        str(r.get("fdaTherapeuticIndication") or ""),
        str(r.get("emaFdaTherapeuticIndication") or ""),
        str(r.get("emaTherapeuticIndication") or ""),
        str(r.get("trialName") or ""),
    ]).lower()
    if any(k in txt for k in ["triple-negative", "triple negative", "tnbc"]):
        return "TNBC"
    if any(k in txt for k in ["her2+", "her2-positive", "her2 positive", "her2-overexpressing"]):
        return "HER2+"
    if any(k in txt for k in ["hr+", "hr-positive", "hormone receptor-positive", "hormone receptor positive", "er+", "er-positive", "her2-low", "esr1", "pik3ca"]):
        return "HR+/HER2-"
    if "brca" in txt and ("her2-" in txt or "her2-negative" in txt):
        return "HER2- (gBRCA)"
    if "her2-" in txt or "her2-negative" in txt:
        return "HR+/HER2-"
    return "Mixed/Unselected"


def parse_hr_ci(txt):
    if not txt:
        return None
    s = str(txt)
    s_clean = (
        s.replace("0..72", "0.72")
        .replace("0.64.00", "0.64 - 1.00")
        .replace("–", "-")
        .replace("—", "-")
        .replace(" to ", " - ")
        .replace("Cl", "CI")
    )
    # Remove p-value expressions so p=0.078 is NEVER misparsed as an HR
    s_nop = re.sub(r'\bp\s*[=<>≤≥]\s*0?\.\d+', ' ', s_clean, flags=re.I)
    # Match HR (CI_lo - CI_hi) strictly requiring lo < hr < hi
    for m in re.finditer(r'(?<![pP]\s=\s)(\d+\.\d+)\s*\((?:[^)]*?CI[,:\s]*)?(\d+\.\d+)\s*[-,]\s*(\d+\.\d+)', s_nop):
        hr, lo, hi = float(m.group(1)), float(m.group(2)), float(m.group(3))
        if 0.10 <= hr <= 3.5 and 0.05 <= lo < hr < hi <= 10.0:
            return {"hr": hr, "lo": lo, "hi": hi}
    # Fallback: HR without CI (must not be preceded by p=, %, or month/year)
    s_nosp = re.sub(r'\d+\.\d+\s*%', ' ', s_nop)
    for m2 in re.finditer(r'(?:HR\s*[=:]?\s*|^|\b)(\d\.\d{2,3})(?:\b)', s_nosp):
        hr = float(m2.group(1))
        if 0.15 <= hr <= 3.0:
            return {"hr": hr, "lo": None, "hi": None}
    return None


def parse_months(txt):
    if not txt:
        return None
    s = str(txt).lower()
    if "not reached" in s or "nr" == s.strip():
        return None
    m = re.search(r'(\d+(?:\.\d+)?)\s*(?:mo|month)', s)
    if m:
        return float(m.group(1))
    m2 = re.search(r'(\d+(?:\.\d+)?)', s)
    if m2 and "%" not in s:
        val = float(m2.group(1))
        if 0.1 <= val <= 180:
            return val
    return None


def parse_pct(txt):
    if not txt:
        return None
    m = re.search(r'(\d+(?:\.\d+)?)\s*%', str(txt))
    if m:
        return float(m.group(1)) / 100.0
    return None


def parse_year(txt):
    if not txt:
        return None
    yrs = re.findall(r'(20\d{2}|19\d{2})', str(txt))
    return int(yrs[0]) if yrs else None


# =============================================================================
# 3. META-ANALYSIS & SURROGACY STATISTICS
# =============================================================================
def dl_meta_log_ratio(y, v):
    """DerSimonian-Laird random-effects meta-analysis on log-scale estimates."""
    y = np.asarray(y, dtype=float)
    v = np.asarray(v, dtype=float)
    k = len(y)
    if k == 0:
        return None
    if k == 1:
        se = math.sqrt(v[0])
        return {
            "k": 1, "est": float(math.exp(y[0])),
            "ci_lo": float(math.exp(y[0] - 1.96 * se)),
            "ci_hi": float(math.exp(y[0] + 1.96 * se)),
            "log_est": float(y[0]), "se": float(se),
            "p_value": float(2 * (1 - stats.norm.cdf(abs(y[0] / se)))) if se > 0 else 1.0,
            "I2": 0.0, "tau2": 0.0,
        }
    w = 1.0 / v
    mu_fe = np.sum(w * y) / np.sum(w)
    Q = float(np.sum(w * (y - mu_fe) ** 2))
    df = k - 1
    C = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (Q - df) / C) if C > 0 else 0.0
    I2 = max(0.0, (Q - df) / Q) * 100.0 if Q > 0 else 0.0
    w_re = 1.0 / (v + tau2)
    mu_re = float(np.sum(w_re * y) / np.sum(w_re))
    se_re = math.sqrt(1.0 / float(np.sum(w_re)))
    z = mu_re / se_re if se_re > 0 else 0.0
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return {
        "k": int(k),
        "est": float(math.exp(mu_re)),
        "ci_lo": float(math.exp(mu_re - 1.96 * se_re)),
        "ci_hi": float(math.exp(mu_re + 1.96 * se_re)),
        "log_est": float(mu_re),
        "se": float(se_re),
        "p_value": p_val,
        "I2": float(I2),
        "tau2": float(tau2),
        "Q": Q,
    }


def weighted_surrogacy_metrics(log_surr, log_os, weights, n_boot=2000):
    """Weighted linear regression of log(HR_OS) on log(HR_surr): R^2_trial, slope, intercept, STE, bootstrap 95% CI."""
    x = np.asarray(log_surr, dtype=float)
    y = np.asarray(log_os, dtype=float)
    w = np.asarray(weights, dtype=float)
    k = len(x)
    if k < 4:
        return {"k": int(k), "R2_trial": None, "R2_ci_lo": None, "R2_ci_hi": None, "slope": None, "intercept": None, "STE": None, "spearman_rho": None, "spearman_p": None}

    def fit_wls(xv, yv, wv):
        ws = wv / np.sum(wv)
        mx = np.sum(ws * xv)
        my = np.sum(ws * yv)
        dx = xv - mx
        dy = yv - my
        sxx = np.sum(ws * dx * dx)
        syy = np.sum(ws * dy * dy)
        sxy = np.sum(ws * dx * dy)
        if sxx <= 1e-12 or syy <= 1e-12:
            return 0.0, 0.0, my, 0.0
        b1 = sxy / sxx
        b0 = my - b1 * mx
        r = sxy / math.sqrt(sxx * syy)
        r2 = r * r
        return float(r2), float(b1), float(b0), float(r)

    r2, b1, b0, r = fit_wls(x, y, w)

    # Prediction interval for Surrogate Threshold Effect (STE):
    # Find largest x0 <= 0 such that b0 + b1*x0 + t_{k-2, 0.975} * s_res * sqrt(1 + 1/k + (x0 - mx)^2 / Sxx_unnorm) <= 0
    yhat = b0 + b1 * x
    # Weighted residual variance
    w_norm = w * (k / np.sum(w))
    rss = np.sum(w_norm * (y - yhat) ** 2)
    s_res = math.sqrt(rss / max(1, k - 2))
    mx = float(np.sum(w_norm * x) / np.sum(w_norm))
    sxx_w = float(np.sum(w_norm * (x - mx) ** 2))
    t_crit = float(stats.t.ppf(0.975, max(1, k - 2)))

    ste = None
    if b1 > 0.05 and sxx_w > 1e-10:
        grid = np.linspace(-2.5, 0.0, 2501)
        upper_pi = b0 + b1 * grid + t_crit * s_res * np.sqrt(1.0 + 1.0 / k + ((grid - mx) ** 2) / sxx_w)
        valid = grid[upper_pi <= 0.0]
        if len(valid) > 0:
            ste = float(math.exp(valid[-1]))

    # Bootstrap 95% CI for R^2_trial & slope
    boot_r2 = []
    boot_b1 = []
    for _ in range(n_boot):
        idx = RNG.integers(0, k, size=k)
        br2, bb1, _, _ = fit_wls(x[idx], y[idx], w[idx])
        boot_r2.append(br2)
        boot_b1.append(bb1)
    r2_lo, r2_hi = float(np.percentile(boot_r2, 2.5)), float(np.percentile(boot_r2, 97.5))
    b1_lo, b1_hi = float(np.percentile(boot_b1, 2.5)), float(np.percentile(boot_b1, 97.5))

    rho, sp_p = stats.spearmanr(x, y)
    # IQWiG / Buyse surrogacy validity tier: R^2 >= 0.70 strong, 0.50-0.69 moderate, <0.50 weak/poor
    tier = "Strong" if r2 >= 0.70 else ("Moderate" if r2 >= 0.50 else "Weak/Poor")
    return {
        "k": int(k),
        "R2_trial": r2,
        "R2_ci_lo": r2_lo,
        "R2_ci_hi": r2_hi,
        "r_weighted": r,
        "slope": b1,
        "slope_ci_lo": b1_lo,
        "slope_ci_hi": b1_hi,
        "intercept": b0,
        "STE": ste,
        "spearman_rho": float(rho),
        "spearman_p": float(sp_p),
        "validity_tier": tier,
    }


# =============================================================================
# 4. MALLER-ZHOU & MIXTURE CURE MODELING + RMST
# =============================================================================
def compute_rmst(times, events, tau):
    """Exact Kaplan-Meier RMST and Greenwood variance up to horizon tau (vectorized O(N))."""
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=int)
    kmf = KaplanMeierFitter().fit(t, e)
    ev_tbl = kmf.event_table
    ev_times = ev_tbl.index.values.astype(float)
    s_all = kmf.survival_function_["KM_estimate"].values.astype(float)

    mask = (ev_times > 0) & (ev_times <= tau)
    t_sub = ev_times[mask]
    s_sub = s_all[mask]
    d_sub = ev_tbl["observed"].values.astype(float)[mask]
    n_sub = ev_tbl["at_risk"].values.astype(float)[mask]

    # Build grid [0, t_1, ..., t_m, tau] with survival value on [grid[i], grid[i+1])
    grid = np.concatenate(([0.0], t_sub, [float(tau)]))
    s_left = np.concatenate(([1.0], s_sub))
    dt = np.diff(grid)
    seg_areas = s_left * dt
    rmst = float(np.sum(seg_areas))

    # Reverse cumulative sum gives integral from t_j to tau for each t_j in t_sub
    # seg_areas[0] is [0, t_1), seg_areas[1] is [t_1, t_2), ..., seg_areas[m] is [t_m, tau]
    tail_areas = np.cumsum(seg_areas[1:][::-1])[::-1]
    valid = (d_sub > 0) & (n_sub > d_sub)
    var_rmst = float(np.sum((tail_areas[valid] ** 2) * d_sub[valid] / (n_sub[valid] * (n_sub[valid] - d_sub[valid]))))
    se = math.sqrt(max(0.0, var_rmst))
    return {
        "tau": float(tau),
        "rmst": rmst,
        "se": se,
        "ci_lo": rmst - 1.96 * se,
        "ci_hi": rmst + 1.96 * se,
    }


def _weibull_nll(t, e, log_k, log_lam):
    eps = 1e-12
    k = math.exp(np.clip(log_k, -4, 4))
    lam = math.exp(np.clip(log_lam, -6, 10))
    u = np.clip(t / lam, eps, 1e6)
    uk = np.power(u, k)
    log_h = math.log(k) - math.log(lam) + (k - 1.0) * np.log(u)
    ll = np.sum(e * log_h - uk)
    return -float(ll) if np.isfinite(ll) else 1e12


def _weibull_cure_nll(t, e, logit_pi, log_k, log_lam):
    eps = 1e-12
    pi = 1.0 / (1.0 + math.exp(-np.clip(logit_pi, -10, 10)))
    k = math.exp(np.clip(log_k, -4, 4))
    lam = math.exp(np.clip(log_lam, -6, 10))
    u = np.clip(t / lam, eps, 1e6)
    uk = np.power(u, k)
    su = np.exp(-uk)
    fu = (k / lam) * np.power(u, k - 1.0) * su
    s_pop = np.clip(pi + (1.0 - pi) * su, eps, 1.0)
    f_pop = np.clip((1.0 - pi) * fu, eps, 1e6)
    ll = np.sum(e * np.log(f_pop) + (1 - e) * np.log(s_pop))
    return -float(ll) if np.isfinite(ll) else 1e12


def _profile_pi_interval(t, e, pi_hat, nll_hat):
    """Profile-likelihood 95% interval for the cure fraction. Returns None if the interval is not bounded."""
    if not np.isfinite(nll_hat) or pi_hat is None:
        return None, None, "not_identified"
    grid = np.unique(np.concatenate([
        np.linspace(0.02, 0.98, 25),
        np.clip([pi_hat - 0.15, pi_hat, pi_hat + 0.15], 0.02, 0.98),
    ]))
    accepted = []
    med_t = float(np.median(t))
    for pi in grid:
        logit = math.log(pi / (1.0 - pi))

        def nll_nuisance(params, logit_fixed=logit):
            return _weibull_cure_nll(t, e, logit_fixed, params[0], params[1])

        r = optimize.minimize(nll_nuisance, [0.2, math.log(max(0.5, med_t))], method="Nelder-Mead",
                              options={"maxiter": 80, "xatol": 1e-3, "fatol": 1e-3})
        if np.isfinite(r.fun) and 2.0 * (float(r.fun) - nll_hat) <= 3.841:
            accepted.append(float(pi))
    if len(accepted) < 2:
        return None, None, "not_identified"
    return float(min(accepted)), float(max(accepted)), "profile_likelihood"


def maller_zhou_and_mixture_cure(times, events, time_unit="years"):
    """
    Maller-Zhou sufficient-follow-up test plus a Weibull mixture cure model.
    A cure fraction is reported only when the optimizer converges and the mixture
    improves the Weibull likelihood by more than the AIC penalty (delta AIC > 2,
    equivalent to a likelihood-ratio statistic above 4). Intervals are profile
    likelihood intervals. A Kaplan-Meier tail standard error is not used as a
    substitute cure interval.
    """
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=int)
    valid = np.isfinite(t) & (t > 0)
    t, e = t[valid], e[valid]
    n = len(t)
    n_ev = int(np.sum(e == 1))
    ev_times = t[e == 1]
    t_max = float(np.max(t)) if n else 0.0
    t_ev_max = float(np.max(ev_times)) if n_ev > 0 else 0.0
    plateau = max(0.0, t_max - t_ev_max)
    lo = max(0.0, 2.0 * t_ev_max - t_max)
    n_tail = int(np.sum((ev_times > lo) & (ev_times <= t_ev_max))) if n_ev else 0
    q_n = n_tail / n if n > 0 else 0.0
    alpha_n = (1.0 - q_n) ** n if n > 0 else 1.0
    mz_pass = bool(alpha_n < 0.05 and plateau > 0)

    kmf = KaplanMeierFitter().fit(t, e)
    s_tail = float(kmf.predict(t_ev_max)) if n_ev > 0 else 1.0

    res_w = optimize.minimize(
        lambda p: _weibull_nll(t, e, p[0], p[1]),
        [0.0, math.log(max(1.0, float(np.median(t))))],
        method="Nelder-Mead",
    )
    nll_w = float(res_w.fun)
    aic_weibull = 2 * 2 + 2 * nll_w
    bic_weibull = 2 * math.log(max(n, 1)) + 2 * nll_w

    best_wc = None
    for init_pi in [max(0.05, min(0.95, s_tail)), 0.5, 0.8]:
        lp = math.log(init_pi / (1.0 - init_pi))
        lam_inits = [float(np.median(ev_times)) if n_ev else float(np.median(t))]
        if n_ev:
            lam_inits.append(float(np.percentile(ev_times, 75)))
        for init_lam in lam_inits:
            r = optimize.minimize(
                lambda p: _weibull_cure_nll(t, e, p[0], p[1], p[2]),
                [lp, 0.2, math.log(max(0.5, init_lam))],
                method="BFGS",
            )
            if best_wc is None or r.fun < best_wc.fun:
                best_wc = r

    converged = bool(best_wc is not None and np.isfinite(best_wc.fun) and (best_wc.success or best_wc.fun < nll_w + 5))
    pi_hat = None
    nll_c = None
    if best_wc is not None and np.isfinite(best_wc.fun):
        pi_hat = float(1.0 / (1.0 + math.exp(-np.clip(best_wc.x[0], -10, 10))))
        nll_c = float(best_wc.fun)
    aic_cure = (2 * 3 + 2 * nll_c) if nll_c is not None else None
    bic_cure = (3 * math.log(max(n, 1)) + 2 * nll_c) if nll_c is not None else None
    delta_aic = (aic_weibull - aic_cure) if aic_cure is not None else None
    # 2 delta log-likelihood = 2 (nll_noncure - nll_cure) = delta AIC + 2
    two_dll = (2.0 * (nll_w - nll_c)) if nll_c is not None else None
    cure_supported = bool(
        converged and delta_aic is not None and delta_aic > 2.0 and two_dll is not None and two_dll > 3.841
    )
    ci_lo = ci_hi = None
    se_method = "not_identified"
    if cure_supported:
        ci_lo, ci_hi, se_method = _profile_pi_interval(t, e, pi_hat, nll_c)
        if ci_lo is None:
            se_method = "not_identified"

    return {
        "n": int(n),
        "events": int(n_ev),
        "time_unit": time_unit,
        "t_max": t_max,
        "t_ev_max": t_ev_max,
        "plateau_duration": plateau,
        "N_n": int(n_tail),
        "q_n": float(q_n),
        "mz_alpha_n": float(alpha_n),
        "mz_pass_005": mz_pass,
        "km_tail_survival": s_tail,
        "weibull_cure_pi": pi_hat,
        "weibull_cure_pi_ci_lo": ci_lo,
        "weibull_cure_pi_ci_hi": ci_hi,
        "aic_non_cure_weibull": aic_weibull,
        "aic_mixture_cure": aic_cure,
        "delta_aic_cure_vs_noncure": delta_aic,
        "lr_stat_2dll": two_dll,
        "optimizer_converged": bool(converged),
        "cure_fraction_identified": cure_supported,
        "cure_interval_method": se_method,
        "bic_non_cure_weibull": bic_weibull,
        "bic_mixture_cure": bic_cure,
        "cure_model_preferred_aic": bool(delta_aic is not None and delta_aic > 2.0),
    }


def eiv_surrogacy(log_surr, log_os, se_surr, weights):
    """Moment-corrected slope of log OS hazard ratio on log surrogate hazard ratio."""
    x = np.asarray(log_surr, dtype=float)
    y = np.asarray(log_os, dtype=float)
    sx = np.asarray(se_surr, dtype=float)
    w = np.asarray(weights, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(sx) & (sx > 0) & np.isfinite(w) & (w > 0)
    x, y, sx, w = x[mask], y[mask], sx[mask], w[mask]
    k = int(len(x))
    if k < 8:
        return {"k": k, "slope_naive": None, "slope_eiv": None, "reliability_ratio": None}
    ws = w / np.sum(w)
    dx = x - np.sum(ws * x)
    dy = y - np.sum(ws * y)
    sxx = float(np.sum(ws * dx * dx))
    sxy = float(np.sum(ws * dx * dy))
    v_me = float(np.sum(ws * sx * sx))
    sxx_true = sxx - v_me
    beta_naive = (sxy / sxx) if sxx > 1e-12 else None
    beta_eiv = (sxy / sxx_true) if sxx_true > 1e-8 else None
    reliability = (sxx_true / sxx) if (sxx > 1e-12 and sxx_true > 0) else None
    return {
        "k": k,
        "slope_naive": None if beta_naive is None else float(beta_naive),
        "slope_eiv": None if beta_eiv is None else float(beta_eiv),
        "reliability_ratio": None if reliability is None else float(reliability),
        "measurement_var": v_me,
    }


def loo_surrogacy_calibration(log_surr, log_os, weights):
    """Leave-one-trial-out calibration of the weighted log-hazard regression."""
    x = np.asarray(log_surr, dtype=float)
    y = np.asarray(log_os, dtype=float)
    w = np.asarray(weights, dtype=float)
    k = len(x)
    pred = np.full(k, np.nan)
    for i in range(k):
        m = np.ones(k, dtype=bool)
        m[i] = False
        if np.sum(w[m]) <= 0:
            continue
        ws = w[m] / np.sum(w[m])
        xv, yv = x[m], y[m]
        dx = xv - np.sum(ws * xv)
        sxx = float(np.sum(ws * dx * dx))
        if sxx <= 1e-12:
            continue
        sxy = float(np.sum(ws * dx * (yv - np.sum(ws * yv))))
        b1 = sxy / sxx
        b0 = float(np.sum(ws * yv) - b1 * np.sum(ws * xv))
        pred[i] = b0 + b1 * x[i]
    ok = np.isfinite(pred) & np.isfinite(y)
    out = {"k": int(ok.sum()), "calibration_slope": None, "calibration_intercept": None, "mae_log_hr": None}
    if int(ok.sum()) >= 8:
        cal = stats.linregress(pred[ok], y[ok])
        out["calibration_slope"] = float(cal.slope)
        out["calibration_intercept"] = float(cal.intercept)
        out["mae_log_hr"] = float(np.mean(np.abs(y[ok] - pred[ok])))
        # Among trials with a surrogate HR below 1, how often the left-out model predicts an OS HR below 1
        surr_benefit = x < 0
        both = ok & surr_benefit
        if int(both.sum()) > 0:
            out["n_surr_hr_below_1"] = int(both.sum())
            out["loo_predicted_os_hr_below_1_n"] = int(np.sum(pred[both] < 0))
            out["loo_predicted_os_hr_below_1_pct"] = float(100.0 * np.mean(pred[both] < 0))
            out["observed_os_hr_below_1_pct"] = float(100.0 * np.mean(y[both] < 0))
    return out


def aalen_johansen_cif(time, cause, horizon):
    """Two-cause Aalen-Johansen cumulative incidence. cause: 0 censor, 1 recurrence, 2 death without recurrence."""
    t = np.asarray(time, dtype=float)
    c = np.asarray(cause, dtype=int)
    mask = np.isfinite(t) & (t > 0)
    t, c = t[mask], c[mask]
    n = len(t)
    if n == 0:
        return {"n": 0, "cif1": None, "cif2": None}
    order = np.argsort(t, kind="mergesort")
    t, c = t[order], c[order]
    # Collapse ties
    uniq = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and t[j] == t[i]:
            j += 1
        uniq.append((float(t[i]), c[i:j]))
        i = j
    at_risk = n
    surv = 1.0
    cif1 = 0.0
    cif2 = 0.0
    for tt, causes in uniq:
        if tt > horizon:
            break
        d1 = int(np.sum(causes == 1))
        d2 = int(np.sum(causes == 2))
        d0 = int(np.sum(causes == 0))
        if at_risk > 0:
            if d1:
                cif1 += surv * (d1 / at_risk)
            if d2:
                cif2 += surv * (d2 / at_risk)
            deaths = d1 + d2
            if deaths:
                surv *= (1.0 - deaths / at_risk)
        at_risk -= (d1 + d2 + d0)
    return {"n": int(n), "cif_recurrence": float(cif1), "cif_death_without_recurrence": float(cif2), "horizon": float(horizon)}


def hr_rel_close(a, b, tol=0.10):
    if a is None or b is None:
        return False
    try:
        a, b = float(a), float(b)
    except Exception:
        return False
    if not (a > 0 and b > 0) or not (np.isfinite(a) and np.isfinite(b)):
        return False
    return abs(math.log(a) - math.log(b)) <= math.log(1.0 + tol)


def ci_brackets(hr, lo, hi):
    try:
        if hr is None or lo is None or hi is None or (isinstance(lo, float) and math.isnan(lo)):
            return False
        hr, lo, hi = float(hr), float(lo), float(hi)
    except Exception:
        return False
    return np.isfinite(hr) and np.isfinite(lo) and np.isfinite(hi) and lo > 0 and lo < hr < hi


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main():
    t0 = time.time()
    print("=" * 72)
    print("STAGE-1 MASTER DETERMINISTIC ANALYSIS — Study")
    print("=" * 72)

    raw_hashes = build_raw_sha256()
    print(f"[0] Locked SHA-256 hashes for {len(raw_hashes)} raw data files.")

    # Load all raw datasets
    df_ct_all = pd.read_csv(RAW_DIR / "primary/ctgov_phase3_breast_all.csv")
    with gzip.open(ENRICHED_DIR / "ctgov_phase3_breast_results_full.json.gz", "rt", encoding="utf-8") as f:
        ct_full = json.load(f)["studies"]
    esmo_all = json.loads((ENRICHED_DIR / "esmo_mcbs_v2_scorecards_official.json").read_text(encoding="utf-8"))
    esmo_bc = [r for r in esmo_all if r.get("tumourType") == "Breast cancers"]
    fda_drugs = json.loads((RAW_DIR / "primary/drugsfda_modern_breast_approvals.json").read_text(encoding="utf-8"))
    ema_all = json.loads((ENRICHED_DIR / "ema_epar_medicines.json").read_text(encoding="utf-8"))["data"]

    # -------------------------------------------------------------------------
    # CENSUS & SCREENING FLOW
    # -------------------------------------------------------------------------
    ct_all_n = len(df_ct_all)
    ct_all_2018_plus = int(df_ct_all["startDate"].astype(str).str[:4].apply(lambda x: x.isdigit() and int(x) >= 2018).sum())
    ct_all_enrollment = int(df_ct_all["enrollment"].dropna().sum())

    excl_reasons = Counter()
    sys_rcts = []
    ct_by_nct = {}
    for s in ct_full:
        nct = s["protocolSection"]["identificationModule"]["nctId"]
        ct_by_nct[nct] = s
        ok, reason = is_systemic_breast_rct(s)
        if ok:
            sys_rcts.append(s)
        else:
            excl_reasons[reason] += 1

    print(f"[1] CT.gov Census: {ct_all_n} Phase III -> {len(ct_full)} w/ results -> {len(sys_rcts)} randomized systemic RCTs (excl: {dict(excl_reasons)})")

    # Classify all 252 systemic RCTs
    trial_rows = []
    for s in sys_rcts:
        ps = s["protocolSection"]
        rs = s["resultsSection"]
        nct = ps["identificationModule"]["nctId"]
        title = ps["identificationModule"].get("briefTitle", "")
        acronym = ps["identificationModule"].get("acronym", "")
        start_yr = parse_year(ps.get("statusModule", {}).get("startDateStruct", {}).get("date"))
        pc_yr = parse_year(ps.get("statusModule", {}).get("primaryCompletionDateStruct", {}).get("date"))
        enroll = ps.get("designModule", {}).get("enrollmentInfo", {}).get("count")
        mask = ps.get("designModule", {}).get("designInfo", {}).get("maskingInfo", {}).get("masking", "UNKNOWN")
        mask_bin = "Open-Label" if mask == "NONE" else ("Blinded" if mask in ("DOUBLE", "TRIPLE", "QUADRUPLE", "SINGLE") else "Unknown")
        sponsor = ps.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("class", "OTHER")
        intrs = "; ".join(a.get("name", "") for a in ps.get("armsInterventionsModule", {}).get("interventions", []))
        subtype = classify_subtype_ctgov(s)
        setting = classify_setting_ctgov(s)
        drug_class = classify_drug_class(title + " " + intrs)
        era = "Modern (2018-2026)" if (pc_yr and pc_yr >= 2018) else "Pre-2018"

        trial_rows.append({
            "nctId": nct, "acronym": acronym, "briefTitle": title,
            "start_year": start_yr, "primary_completion_year": pc_yr,
            "era": era, "enrollment": enroll, "masking": mask, "masking_binary": mask_bin,
            "sponsor_class": sponsor, "subtype": subtype, "setting": setting,
            "drug_class": drug_class,
        })
    df_sys = pd.DataFrame(trial_rows)
    df_sys.to_csv(RES_DIR / "systemic_breast_phase3_rcts_252.csv", index=False)

    # -------------------------------------------------------------------------
    # MODULE 1: SURROGATE-TO-OS ATTENUATION, R^2_trial, STE, RHR & NNT
    # -------------------------------------------------------------------------
    # 1A. Extract structured paired Surrogate + OS HRs from CT.gov v2 (strictly aligned!)
    # Helper to determine arm role (EXP vs CTRL) inside an outcome measure
    def get_arm_roles(ps):
        arms = ps.get("armsInterventionsModule", {}).get("armGroups", [])
        exp_labels = [a.get("label", "").lower() for a in arms if a.get("type") == "EXPERIMENTAL"]
        ctrl_labels = [a.get("label", "").lower() for a in arms if a.get("type") in ("ACTIVE_COMPARATOR", "PLACEBO_COMPARATOR", "NO_INTERVENTION", "SHAM_COMPARATOR")]
        return exp_labels, ctrl_labels

    def label_role(title, exp_labels, ctrl_labels):
        t = (title or "").lower()
        if not exp_labels or not ctrl_labels:
            return None
        def best_sim(labels):
            best = 0.0
            t_toks = set(re.findall(r'[a-z0-9]+', t))
            for lb in labels:
                if lb and (lb in t or t in lb):
                    best = max(best, 1.0)
                l_toks = set(re.findall(r'[a-z0-9]+', lb))
                if l_toks:
                    best = max(best, len(l_toks & t_toks) / len(l_toks))
            return best
        es, cs = best_sim(exp_labels), best_sim(ctrl_labels)
        if es > cs and es >= 0.35:
            return "EXP"
        if cs > es and cs >= 0.35:
            return "CTRL"
        return None

    # Build ESMO lookup by NCT for cross-validation & combined registry
    esmo_by_nct = {}
    esmo_rows = []
    for r in esmo_bc:
        nct = (r.get("nct") or "").strip()
        pfs = parse_hr_ci(r.get("pfsHr"))
        dfs = parse_hr_ci(r.get("dfsHr"))
        os_ = parse_hr_ci(r.get("osHr"))
        surr = pfs or dfs
        surr_ep = "PFS" if pfs else ("iDFS/DFS/EFS" if dfs else ("pCR" if r.get("pcrGain") else "Other"))
        forms = r.get("formsV2") or []
        is_curative = any("Form 1" in str(x) for x in forms)
        setting = "Early" if is_curative else "Metastatic"
        subtype = classify_subtype_esmo(r)
        drug_class = classify_drug_class(
            str(r.get("testedAgent") or "") + " " + str(r.get("therapeuticClass") or "") + " " + str(r.get("therapeuticSubClass") or "")
        )
        fda_yr = parse_year(r.get("fdaApproval"))
        ema_yr = parse_year(r.get("emaApproval"))
        appr_yr = fda_yr or ema_yr or parse_year(r.get("issueDate"))
        cur_score = r.get("finalCurativeScoreV2") or ""
        noncur_score = r.get("finalNonCurativeScoreV2") or ""
        scb = (cur_score in ("A", "B")) if is_curative else (str(noncur_score) in ("4", "5"))
        os_raw = str(r.get("osHr") or "")
        os_raw_l = os_raw.lower()
        os_immature = ("immature" in os_raw_l) or (not os_ and "pending" in str(r.get("typeOfPendingData") or "").lower() and "os" in str(r.get("typeOfPendingData") or "").lower())
        os_posthoc = any(k in os_raw_l for k in ["exploratory", "post hoc", "post-hoc", "unplanned", "not eligible"])

        # Compute absolute ARR & NNT where survival probabilities or medians are reported
        # For curative: dfsControl / dfsGain or efsControl / efsGain (percentage points)
        dfs_ctrl_pct = parse_pct(r.get("dfsControl")) or parse_pct(r.get("efsControl"))
        dfs_gain_pct = parse_pct(r.get("dfsGain")) or parse_pct(r.get("efsGain"))
        pcr_ctrl_pct = parse_pct(r.get("pcrControl"))
        pcr_gain_pct = parse_pct(r.get("pcrGain"))
        pfs_ctrl_mo = parse_months(r.get("pfsControl"))
        pfs_gain_mo = parse_months(r.get("pfsGain"))
        os_ctrl_mo = parse_months(r.get("osControl"))
        os_gain_mo = parse_months(r.get("osGain"))
        # For metastatic: derive 12-mo PFS ARR and 24-mo OS ARR from exponential survival S(t)=exp(-ln(2)*t/m)
        arr_surr = dfs_gain_pct
        nnt_surr = (1.0 / arr_surr) if (arr_surr and arr_surr > 0) else None
        if not is_curative and pfs_ctrl_mo and pfs and pfs["hr"] < 1.0:
            s_c12 = math.exp(-math.log(2) * 12.0 / pfs_ctrl_mo)
            s_e12 = s_c12 ** pfs["hr"]
            arr_surr = max(0.0, s_e12 - s_c12)
            nnt_surr = (1.0 / arr_surr) if arr_surr > 0.001 else None
        arr_os_24 = None
        nnt_os_24 = None
        if not is_curative and os_ctrl_mo and os_ and os_["hr"] < 1.0:
            s_c24 = math.exp(-math.log(2) * 24.0 / os_ctrl_mo)
            s_e24 = s_c24 ** os_["hr"]
            arr_os_24 = max(0.0, s_e24 - s_c24)
            nnt_os_24 = (1.0 / arr_os_24) if arr_os_24 > 0.001 else None

        row = {
            "scorecardId": r.get("scorecardId"),
            "nctId": nct,
            "trialName": r.get("trialName"),
            "testedAgent": r.get("testedAgent"),
            "controlArm": r.get("controlArm"),
            "subtype": subtype,
            "setting": setting,
            "drug_class": drug_class,
            "formsV2": ",".join(forms),
            "esmo_grade": cur_score if is_curative else str(noncur_score),
            "esmo_scb": bool(scb),
            "fda_approval": r.get("fdaApproval") or "",
            "ema_approval": r.get("emaApproval") or "",
            "approval_year": appr_yr,
            "modern_2018_plus": bool(appr_yr and appr_yr >= 2018),
            "surr_endpoint": surr_ep,
            "surr_hr": surr["hr"] if surr else None,
            "surr_lo": surr["lo"] if surr else None,
            "surr_hi": surr["hi"] if surr else None,
            "os_hr": os_["hr"] if os_ else None,
            "os_lo": os_["lo"] if os_ else None,
            "os_hi": os_["hi"] if os_ else None,
            "os_immature": bool(os_immature),
            "os_posthoc": bool(os_posthoc),
            "os_raw": os_raw,
            "pfs_ctrl_mo": pfs_ctrl_mo,
            "pfs_gain_mo": pfs_gain_mo,
            "os_ctrl_mo": os_ctrl_mo,
            "os_gain_mo": os_gain_mo,
            "dfs_ctrl_pct": dfs_ctrl_pct,
            "dfs_gain_pct": dfs_gain_pct,
            "pcr_ctrl_pct": pcr_ctrl_pct,
            "pcr_gain_pct": pcr_gain_pct,
            "arr_surr": arr_surr,
            "nnt_surr": nnt_surr,
            "arr_os_24": arr_os_24,
            "nnt_os_24": nnt_os_24,
            "qol_adj": r.get("qolAdjustmentV2") or "",
            "tox_adj": r.get("toxicityAdjustmentV2") or "",
            "pending_data": r.get("pendingData") or "",
        }
        esmo_rows.append(row)
        # keep primary/highest-info entry per NCT if duplicate (e.g., HER2CLIMB ITT vs brain mets, VIKTORIA triplet vs doublet)
        if nct and (nct not in esmo_by_nct or (row["os_hr"] is not None and esmo_by_nct[nct]["os_hr"] is None)):
            esmo_by_nct[nct] = row

    df_esmo = pd.DataFrame(esmo_rows)
    df_esmo.to_csv(RES_DIR / "esmo_mcbs_v2_breast_63.csv", index=False)

    # Extract CT.gov v2 structured HRs for all 252 randomized systemic Phase III breast RCTs
    ct_paired = []
    ct_surr_only = []
    for s in sys_rcts:
        ps = s["protocolSection"]
        rs = s["resultsSection"]
        nct = ps["identificationModule"]["nctId"]
        title = ps["identificationModule"].get("briefTitle", "")
        acronym = ps["identificationModule"].get("acronym", "")
        enroll = ps.get("designModule", {}).get("enrollmentInfo", {}).get("count") or 0
        pc_yr = parse_year(ps.get("statusModule", {}).get("primaryCompletionDateStruct", {}).get("date"))
        mask = ps.get("designModule", {}).get("designInfo", {}).get("maskingInfo", {}).get("masking", "UNKNOWN")
        subtype = classify_subtype_ctgov(s)
        setting = classify_setting_ctgov(s)
        intrs = "; ".join(a.get("name", "") for a in ps.get("armsInterventionsModule", {}).get("interventions", []))
        drug_class = classify_drug_class(title + " " + intrs)
        exp_labels, ctrl_labels = get_arm_roles(ps)

        om = rs.get("outcomeMeasuresModule", {}).get("outcomeMeasures", [])
        surr_cands, os_cands = [], []
        for m in om:
            mt = (m.get("title") or "").lower()
            mtype = m.get("type", "")
            groups = {g["id"]: g.get("title", "") for g in m.get("groups", [])}
            is_os = any(k in mt for k in ["overall survival", "(os)", " os ", "os at"]) or mt.strip() == "os"
            is_surr = (not is_os) and any(k in mt for k in [
                "progression-free", "progression free", "pfs",
                "invasive disease-free", "idfs", "disease-free", "disease free", "dfs",
                "event-free", "event free", "efs", "recurrence-free", "relapse-free", "rfs",
                "distant disease-free", "drfs", "time to progression", "ttp"
            ])
            if not (is_os or is_surr):
                continue
            ep_cat = "OS" if is_os else (
                "iDFS/DFS/EFS" if any(k in mt for k in ["idfs", "dfs", "disease-free", "disease free", "efs", "event-free", "event free", "rfs", "recurrence", "relapse", "distant"]) else "PFS"
            )
            for an in m.get("analyses", []):
                ptype = (an.get("paramType") or "").lower()
                if "hazard ratio" not in ptype and ptype != "hr":
                    continue
                try:
                    val = float(an["paramValue"])
                    lo = float(an["ciLowerLimit"]) if an.get("ciLowerLimit") is not None else None
                    hi = float(an["ciUpperLimit"]) if an.get("ciUpperLimit") is not None else None
                except Exception:
                    continue
                if not (0.05 < val < 5.0):
                    continue
                if lo is not None and hi is not None and not (0.01 < lo < val < hi < 15.0):
                    continue
                gids = an.get("groupIds", [])
                gnames = [groups.get(g, "") for g in gids]
                gdesc = ((an.get("groupDescription") or "") + " " + (an.get("estimateComment") or "")).lower()
                # Check if explicitly Control vs Experimental (inverted relative to Exp/Ctrl)
                r0 = label_role(gnames[0], exp_labels, ctrl_labels) if len(gnames) >= 2 else None
                r1 = label_role(gnames[1], exp_labels, ctrl_labels) if len(gnames) >= 2 else None
                inverted = False
                if "control" in gdesc[:60] and "vs" in gdesc[:80] and gdesc.find("control") < gdesc.find("vs"):
                    inverted = True
                # Priority score: PRIMARY outcome measure + 95% CI + ITT (not subgroup)
                prio = (10 if mtype == "PRIMARY" else 0) + (5 if (lo and hi) else 0)
                if any(sub_kw in mt for sub_kw in ["subgroup", "pik3ca", "esr1", "pd-l1", "brca", "asian", "japanese", "chinese"]):
                    prio -= 2
                if "primary" in mt or "itt" in mt or "all randomized" in mt:
                    prio += 3
                rec = {
                    "hr": val, "lo": lo, "hi": hi, "ep": ep_cat, "title": m.get("title", ""),
                    "gids": tuple(gids[:2]), "gnames": gnames[:2], "roles": (r0, r1),
                    "inverted_flag": inverted, "prio": prio,
                }
                if is_os:
                    os_cands.append(rec)
                else:
                    surr_cands.append(rec)

        surr_cands.sort(key=lambda x: x["prio"], reverse=True)
        os_cands.sort(key=lambda x: x["prio"], reverse=True)

        if surr_cands and os_cands:
            s_best = surr_cands[0]
            # Prefer OS candidate with matching arm pair (same group names)
            o_best = os_cands[0]
            for oc in os_cands:
                if oc["gnames"] == s_best["gnames"]:
                    o_best = oc
                    break
            # Cross-check against ESMO-MCBS if present to guarantee exact Exp/Ctrl directionality
            shr, slo, shi = s_best["hr"], s_best["lo"], s_best["hi"]
            ohr, olo, ohi = o_best["hr"], o_best["lo"], o_best["hi"]
            # Check orientation consistency: if NCT04740918 (KATE3) or mismatched arm ordering between surr & os
            # Verify via group order: if s_best roles=(CTRL, EXP) and o_best roles=(EXP, CTRL), flip one
            if s_best["roles"] == ("CTRL", "EXP") and o_best["roles"] == ("EXP", "CTRL"):
                shr, slo, shi = 1.0 / shr, (1.0 / shi if shi else None), (1.0 / slo if slo else None)
            elif s_best["roles"] == ("EXP", "CTRL") and o_best["roles"] == ("CTRL", "EXP"):
                ohr, olo, ohi = 1.0 / ohr, (1.0 / ohi if ohi else None), (1.0 / olo if olo else None)
            elif s_best["roles"] == ("CTRL", "EXP") and o_best["roles"] == ("CTRL", "EXP"):
                # Check against ESMO if present; otherwise if BOTH are > 1.0 and ESMO < 1.0, invert both
                if nct in esmo_by_nct and esmo_by_nct[nct]["surr_hr"] and esmo_by_nct[nct]["surr_hr"] < 1.0 and shr > 1.0:
                    shr, slo, shi = 1.0 / shr, (1.0 / shi if shi else None), (1.0 / slo if slo else None)
                    ohr, olo, ohi = 1.0 / ohr, (1.0 / ohi if ohi else None), (1.0 / olo if olo else None)
            # Final ESMO cross-check for single-endpoint flip detection (e.g., if |shr - 1/esmo_shr| < 0.05)
            if nct in esmo_by_nct:
                er = esmo_by_nct[nct]
                if er["surr_hr"] and abs(1.0 / shr - er["surr_hr"]) < 0.05 and abs(shr - er["surr_hr"]) > 0.15:
                    shr, slo, shi = 1.0 / shr, (1.0 / shi if shi else None), (1.0 / slo if slo else None)
                if er["os_hr"] and abs(1.0 / ohr - er["os_hr"]) < 0.05 and abs(ohr - er["os_hr"]) > 0.15:
                    ohr, olo, ohi = 1.0 / ohr, (1.0 / ohi if ohi else None), (1.0 / olo if olo else None)

            ct_paired.append({
                "nctId": nct, "trialName": acronym or title[:45],
                "source": "CT.gov v2", "in_esmo": nct in esmo_by_nct,
                "subtype": subtype, "setting": setting, "drug_class": drug_class,
                "enrollment": int(enroll), "primary_completion_year": pc_yr,
                "modern_2018_plus": bool(pc_yr and pc_yr >= 2018),
                "masking": mask, "surr_endpoint": s_best["ep"],
                "surr_hr": shr, "surr_lo": slo, "surr_hi": shi,
                "os_hr": ohr, "os_lo": olo, "os_hi": ohi,
            })
        elif surr_cands:
            s_best = surr_cands[0]
            ct_surr_only.append({
                "nctId": nct, "trialName": acronym or title[:45],
                "subtype": subtype, "setting": setting, "drug_class": drug_class,
                "enrollment": int(enroll), "primary_completion_year": pc_yr,
                "masking": mask, "surr_endpoint": s_best["ep"],
                "surr_hr": s_best["hr"], "surr_lo": s_best["lo"], "surr_hi": s_best["hi"],
            })

    df_ct_paired = pd.DataFrame(ct_paired)
    df_ct_paired.to_csv(RES_DIR / "ctgov_paired_surrogate_os_hrs.csv", index=False)

    # Check concordance between CT.gov v2 and ESMO-MCBS v2.0 on overlapping paired trials
    overlap_conc = []
    for _, row in df_ct_paired.iterrows():
        nct = row["nctId"]
        if nct in esmo_by_nct:
            er = esmo_by_nct[nct]
            if er["surr_hr"] and er["os_hr"]:
                overlap_conc.append({
                    "nctId": nct, "trialName": er["trialName"],
                    "ct_surr_hr": row["surr_hr"], "esmo_surr_hr": er["surr_hr"],
                    "ct_os_hr": row["os_hr"], "esmo_os_hr": er["os_hr"],
                    "diff_surr": abs(row["surr_hr"] - er["surr_hr"]),
                    "diff_os": abs(row["os_hr"] - er["os_hr"]),
                })
    df_conc = pd.DataFrame(overlap_conc)
    conc_summary = {
        "n_overlap_paired": len(df_conc),
        "surr_pearson_r": float(stats.pearsonr(df_conc["ct_surr_hr"], df_conc["esmo_surr_hr"])[0]) if len(df_conc) >= 3 else None,
        "os_pearson_r": float(stats.pearsonr(df_conc["ct_os_hr"], df_conc["esmo_os_hr"])[0]) if len(df_conc) >= 3 else None,
        "median_abs_diff_surr": float(df_conc["diff_surr"].median()) if len(df_conc) else None,
        "median_abs_diff_os": float(df_conc["diff_os"].median()) if len(df_conc) else None,
    }
    print(f"[2] CT.gov v2 paired Surr+OS HR trials: {len(df_ct_paired)} (overlap w/ ESMO paired: {len(df_conc)}, r_surr={conc_summary['surr_pearson_r']:.3f}, r_os={conc_summary['os_pearson_r']:.3f})")

    # Enrollment is taken from ClinicalTrials.gov. No imputed sample size is used.
    enroll_lookup = {}
    for _, row in df_ct_all.iterrows():
        en = row["enrollment"]
        if pd.notna(en) and float(en) > 0:
            enroll_lookup[str(row["nctId"])] = int(round(float(en)))
    for nct, s in ct_by_nct.items():
        c = s["protocolSection"].get("designModule", {}).get("enrollmentInfo", {}).get("count")
        if c and int(c) > 0:
            enroll_lookup[nct] = int(c)

    def blank_pair_flags():
        return {
            "os_posthoc": False,
            "estimand": "registry_ITT",
            "hr_source": "CT.gov v2",
            "esmo_substitution": "not_applicable",
            "esmo_alt_surr_hr": None,
            "esmo_alt_os_hr": None,
            "esmo_alt_os_posthoc": None,
        }

    unified_pairs = {}
    for _, r in df_ct_paired.iterrows():
        rec = dict(r)
        nct = rec["nctId"]
        en = int(rec["enrollment"]) if pd.notna(rec["enrollment"]) and int(rec["enrollment"]) > 0 else enroll_lookup.get(nct)
        rec["enrollment"] = en
        rec["enrollment_verified"] = bool(en)
        rec.update(blank_pair_flags())
        rec["in_esmo"] = bool(rec.get("in_esmo"))
        unified_pairs[nct] = rec

    n_substituted = 0
    n_refused = 0
    for nct, er in esmo_by_nct.items():
        if not (er["surr_hr"] and er["os_hr"]):
            continue
        surr_lo = er["surr_lo"] if ci_brackets(er["surr_hr"], er["surr_lo"], er["surr_hi"]) else None
        surr_hi = er["surr_hi"] if surr_lo is not None else None
        os_lo = er["os_lo"] if ci_brackets(er["os_hr"], er["os_lo"], er["os_hi"]) else None
        os_hi = er["os_hi"] if os_lo is not None else None
        if nct in unified_pairs:
            u = unified_pairs[nct]
            u["esmo_alt_surr_hr"] = er["surr_hr"]
            u["esmo_alt_os_hr"] = er["os_hr"]
            u["esmo_alt_os_posthoc"] = bool(er.get("os_posthoc"))
            u["esmo_grade"] = er["esmo_grade"]
            u["esmo_scb"] = er["esmo_scb"]
            u["in_esmo"] = True
            # Accept an ESMO pair only when it is the same contrast: not post hoc, both
            # intervals are internally valid, and each point estimate lies inside the other
            # interval. Mature updates of one intention-to-treat analysis pass. Biomarker
            # subsets, exploratory overall survival, and intervals that do not belong to
            # the stated hazard ratio do not.
            concordant = (
                (not er.get("os_posthoc"))
                and surr_lo is not None and os_lo is not None
                and ci_brackets(u["surr_hr"], u["surr_lo"], u["surr_hi"])
                and ci_brackets(u["os_hr"], u["os_lo"], u["os_hi"])
                and (float(u["surr_lo"]) < float(er["surr_hr"]) < float(u["surr_hi"]))
                and (float(surr_lo) < float(u["surr_hr"]) < float(surr_hi))
                and (float(u["os_lo"]) < float(er["os_hr"]) < float(u["os_hi"]))
                and (float(os_lo) < float(u["os_hr"]) < float(os_hi))
            )
            if concordant:
                u["surr_hr"], u["surr_lo"], u["surr_hi"] = er["surr_hr"], surr_lo, surr_hi
                u["os_hr"], u["os_lo"], u["os_hi"] = er["os_hr"], os_lo, os_hi
                u["hr_source"] = "ESMO-MCBS v2.0 concordant with registry ITT"
                u["estimand"] = "concordant_ITT"
                u["esmo_substitution"] = "accepted_same_estimand"
                u["source"] = "ESMO concordant with registry ITT"
                if er["trialName"]:
                    u["trialName"] = er["trialName"]
                if er["subtype"] != "Mixed/Unselected":
                    u["subtype"] = er["subtype"]
                u["setting"] = er["setting"]
                if er["drug_class"] != "Cytotoxic/Other":
                    u["drug_class"] = er["drug_class"]
                n_substituted += 1
            else:
                u["esmo_substitution"] = "refused_discordant_or_posthoc"
                u["hr_source"] = "CT.gov v2 ITT"
                u["source"] = "CT.gov v2 ITT"
                n_refused += 1
        else:
            en = enroll_lookup.get(nct)
            unified_pairs[nct] = {
                "nctId": nct, "trialName": er["trialName"],
                "source": "ESMO-MCBS v2.0", "in_esmo": True,
                "subtype": er["subtype"], "setting": er["setting"], "drug_class": er["drug_class"],
                "enrollment": en, "enrollment_verified": bool(en),
                "primary_completion_year": er["approval_year"],
                "modern_2018_plus": er["modern_2018_plus"], "masking": "UNKNOWN",
                "surr_endpoint": er["surr_endpoint"],
                "surr_hr": er["surr_hr"], "surr_lo": surr_lo, "surr_hi": surr_hi,
                "os_hr": er["os_hr"], "os_lo": os_lo, "os_hi": os_hi,
                "esmo_grade": er["esmo_grade"], "esmo_scb": er["esmo_scb"],
                "os_posthoc": bool(er.get("os_posthoc")),
                "estimand": "esmo_only",
                "hr_source": "ESMO-MCBS v2.0",
                "esmo_substitution": "esmo_only_no_registry_pair",
                "esmo_alt_surr_hr": None, "esmo_alt_os_hr": None, "esmo_alt_os_posthoc": None,
            }

    def annotate_effects(df):
        def calc_se(lo, hi):
            if pd.notna(lo) and pd.notna(hi) and float(lo) > 0 and float(hi) > float(lo):
                return (math.log(float(hi)) - math.log(float(lo))) / (2.0 * 1.96)
            return np.nan

        df = df.copy()
        df["log_surr"] = np.log(df["surr_hr"].astype(float))
        df["log_os"] = np.log(df["os_hr"].astype(float))
        df["se_surr"] = [calc_se(a, b) for a, b in zip(df["surr_lo"], df["surr_hi"])]
        df["se_os"] = [calc_se(a, b) for a, b in zip(df["os_lo"], df["os_hi"])]
        df["log_rhr"] = df["log_os"] - df["log_surr"]
        df["rhr"] = np.exp(df["log_rhr"])
        var = df["se_os"] ** 2 + df["se_surr"] ** 2 - 2 * 0.50 * df["se_os"] * df["se_surr"]
        df["var_log_rhr"] = np.where(np.isfinite(var), np.maximum(var, 1e-6), np.nan)
        df["enrollment_verified"] = df["enrollment"].apply(lambda v: bool(pd.notna(v) and float(v) > 0))
        df["weight_n"] = df["enrollment"].where(df["enrollment_verified"], np.nan).astype(float)
        if "os_posthoc" not in df.columns:
            df["os_posthoc"] = False
        df["os_posthoc"] = df["os_posthoc"].fillna(False).astype(bool)
        df["surr_positive"] = (df["surr_hr"] < 1.0) & df["surr_hi"].notna() & (df["surr_hi"] < 1.0)
        df["os_positive"] = (
            (df["os_hr"] < 1.0) & df["os_hi"].notna() & (df["os_hi"] < 1.0) & (~df["os_posthoc"])
        )
        return df

    df_uni = annotate_effects(pd.DataFrame(list(unified_pairs.values())))
    df_uni.to_csv(RES_DIR / "master_paired_surrogate_os_corpus.csv", index=False)

    # Registry-only sensitivity uses the posted ITT pair and never an ESMO substitute.
    reg_rows = []
    for _, r in df_ct_paired.iterrows():
        rec = dict(r)
        nct = rec["nctId"]
        en = int(rec["enrollment"]) if pd.notna(rec["enrollment"]) and int(rec["enrollment"]) > 0 else enroll_lookup.get(nct)
        rec["enrollment"] = en
        rec["source"] = "CT.gov v2 ITT"
        rec["os_posthoc"] = False
        rec["estimand"] = "registry_ITT"
        rec["hr_source"] = "CT.gov v2"
        reg_rows.append(rec)
    df_registry = annotate_effects(pd.DataFrame(reg_rows))

    def summarize_stratum(sub_df):
        if sub_df is None or len(sub_df) == 0:
            return None
        wdf = sub_df[sub_df["enrollment_verified"] & np.isfinite(sub_df["log_surr"]) & np.isfinite(sub_df["log_os"])]
        surr_m = weighted_surrogacy_metrics(wdf["log_surr"], wdf["log_os"], wdf["weight_n"]) if len(wdf) >= 4 else {
            "k": int(len(wdf)), "R2_trial": None, "R2_ci_lo": None, "R2_ci_hi": None,
            "slope": None, "intercept": None, "STE": None,
        }
        rhr_df = sub_df[np.isfinite(sub_df["log_rhr"]) & np.isfinite(sub_df["var_log_rhr"])]
        rhr_m = dl_meta_log_ratio(rhr_df["log_rhr"], rhr_df["var_log_rhr"]) if len(rhr_df) else None
        sp = sub_df[sub_df["surr_positive"]]
        sp_r = sp[np.isfinite(sp["log_rhr"]) & np.isfinite(sp["var_log_rhr"])]
        rhr_pos = dl_meta_log_ratio(sp_r["log_rhr"], sp_r["var_log_rhr"]) if len(sp_r) else None
        rho_df = sub_df[np.isfinite(sub_df["se_os"]) & np.isfinite(sub_df["se_surr"])].copy()
        if len(rho_df):
            v0 = np.maximum(rho_df["se_os"] ** 2 + rho_df["se_surr"] ** 2, 1e-6)
            rhr_rho0 = dl_meta_log_ratio(rho_df["log_rhr"], v0)
        else:
            rhr_rho0 = None
        known_n = sub_df.loc[sub_df["enrollment_verified"], "enrollment"]
        return {
            "k": int(len(sub_df)),
            "k_enrollment_weighted": int(len(wdf)),
            "n_enrollment_unverified": int((~sub_df["enrollment_verified"]).sum()),
            "total_enrollment": int(known_n.sum()) if len(known_n) else 0,
            "median_surr_hr": float(sub_df["surr_hr"].median()),
            "median_os_hr": float(sub_df["os_hr"].median()),
            "surr_positive_n": int(sub_df["surr_positive"].sum()),
            "os_positive_among_surr_pos_n": int((sub_df["surr_positive"] & sub_df["os_positive"]).sum()),
            "os_translation_rate_pct": float(100.0 * (sub_df["surr_positive"] & sub_df["os_positive"]).sum() / max(1, sub_df["surr_positive"].sum())),
            "surrogacy": surr_m,
            "pooled_rhr_all": rhr_m,
            "pooled_rhr_surr_positive": rhr_pos,
            "pooled_rhr_rho0_sens": rhr_rho0,
        }

    w_primary = df_uni[df_uni["enrollment_verified"] & np.isfinite(df_uni["se_surr"])]
    mod1 = {
        "estimand_rule": (
            "Primary hazard ratios are the ClinicalTrials.gov intention-to-treat pair when posted. "
            "An ESMO-MCBS estimate replaces that pair only when overall survival is not described as "
            "exploratory or post hoc, both confidence intervals bracket their own hazard ratios, and each "
            "point estimate lies inside the other interval. Confidence intervals are never borrowed from a "
            "discordant estimate. Trials without a posted enrollment are excluded from enrollment-weighted "
            "regression and are not assigned an imputed sample size."
        ),
        "esmo_substitution_accepted_n": int(n_substituted),
        "esmo_substitution_refused_n": int(n_refused),
        "sources_breakdown": Counter(df_uni["source"]).most_common(),
        "ctgov_esmo_concordance": conc_summary,
        "overall": summarize_stratum(df_uni),
        "registry_itt_only": summarize_stratum(df_registry),
        "ctgov_only_sensitivity": summarize_stratum(df_registry),
        "esmo_only_sensitivity": summarize_stratum(df_uni[df_uni["source"] == "ESMO-MCBS v2.0"]),
        "modern_2018_plus": summarize_stratum(df_uni[df_uni["modern_2018_plus"].fillna(False)]),
        "pre_2018": summarize_stratum(df_uni[~df_uni["modern_2018_plus"].fillna(False)]),
        "by_setting": {k: summarize_stratum(g) for k, g in df_uni.groupby("setting")},
        "by_subtype": {k: summarize_stratum(g) for k, g in df_uni.groupby("subtype")},
        "by_drug_class": {k: summarize_stratum(g) for k, g in df_uni.groupby("drug_class")},
        "eiv_measurement_error": eiv_surrogacy(w_primary["log_surr"], w_primary["log_os"], w_primary["se_surr"], w_primary["weight_n"]),
        "loo_calibration": loo_surrogacy_calibration(
            df_uni.loc[df_uni["enrollment_verified"], "log_surr"],
            df_uni.loc[df_uni["enrollment_verified"], "log_os"],
            df_uni.loc[df_uni["enrollment_verified"], "weight_n"],
        ),
    }
    ov = mod1["overall"]
    reg = mod1["registry_itt_only"]
    print(f"[3] Primary paired corpus: k={ov['k']} (weighted k={ov['k_enrollment_weighted']}, verified N={ov['total_enrollment']:,}; ESMO substitution accepted {n_substituted}, refused {n_refused})")
    print(f"    R2={ov['surrogacy']['R2_trial']}, STE={ov['surrogacy']['STE']}, RHR_pos={None if not ov['pooled_rhr_surr_positive'] else ov['pooled_rhr_surr_positive']['est']}")
    print(f"    Registry-only translation {reg['os_positive_among_surr_pos_n']}/{reg['surr_positive_n']} ({reg['os_translation_rate_pct']:.1f}%)")
    for sub, st in mod1["by_subtype"].items():
        r2v = st["surrogacy"]["R2_trial"]
        rhrp = st["pooled_rhr_surr_positive"]["est"] if st["pooled_rhr_surr_positive"] else None
        print(f"    Subtype {sub:16s}: k={st['k']:2d}, surr_pos={st['surr_positive_n']:2d}, OS_trans={st['os_positive_among_surr_pos_n']}/{st['surr_positive_n']} ({st['os_translation_rate_pct']:5.1f}%), R2={r2v if r2v is not None else float('nan'):.3f}, RHR_pos={rhrp if rhrp else float('nan'):.3f}")

    # -------------------------------------------------------------------------
    # MODULE 2: DIFFERENTIAL NON-ADMINISTRATIVE CENSORING & TIGHT-BOUNDED lambda*
    # -------------------------------------------------------------------------
    pf_rows = []
    for s in sys_rcts:
        ps = s["protocolSection"]
        rs = s["resultsSection"]
        nct = ps["identificationModule"]["nctId"]
        title = ps["identificationModule"].get("briefTitle", "")
        acronym = ps["identificationModule"].get("acronym", "")
        mask = ps.get("designModule", {}).get("designInfo", {}).get("maskingInfo", {}).get("masking", "UNKNOWN")
        if mask == "NONE":
            mask_bin = "Open-Label"
        elif mask in ("DOUBLE", "TRIPLE", "QUADRUPLE"):
            mask_bin = "Blinded"
        else:
            continue
        exp_labels, ctrl_labels = get_arm_roles(ps)
        pf = rs.get("participantFlowModule", {})
        pf_groups = pf.get("groups", [])
        if not pf_groups or not exp_labels or not ctrl_labels:
            continue
        roles = {g["id"]: label_role(g.get("title", ""), exp_labels, ctrl_labels) for g in pf_groups}
        exp_ids = [gid for gid, r in roles.items() if r == "EXP"]
        ctrl_ids = [gid for gid, r in roles.items() if r == "CTRL"]
        if not exp_ids or not ctrl_ids:
            continue

        # Select primary treatment period (period with largest total STARTED subjects that also has dropWithdraws)
        periods = pf.get("periods", [])
        best_per = None
        best_score = -1
        for per in periods:
            st_map = {}
            for ms in per.get("milestones", []):
                if (ms.get("type") or "").upper() == "STARTED":
                    for a in ms.get("achievements", []):
                        try:
                            st_map[a["groupId"]] = int(a["numSubjects"])
                        except Exception:
                            pass
            n_tot = sum(st_map.values())
            has_dw = len(per.get("dropWithdraws", [])) > 0
            score = (1000000 if has_dw else 0) + n_tot
            if score > best_score and n_tot > 0:
                best_score = score
                best_per = (per, st_map)
        if not best_per:
            continue
        per, started = best_per
        n_e = sum(started.get(g, 0) for g in exp_ids)
        n_c = sum(started.get(g, 0) for g in ctrl_ids)
        if n_e < 20 or n_c < 20:
            continue

        ae_e = ae_c = wd_e = wd_c = ltfu_e = ltfu_c = 0
        has_ae_row = has_wd_row = has_ltfu_row = False
        for dr in per.get("dropWithdraws", []):
            rt = (dr.get("type") or "").lower()
            is_ae = ("adverse" in rt or "toxicity" in rt)
            is_wd = ("withdrawal by subject" in rt or "withdrew consent" in rt or "subject decision" in rt or "patient decision" in rt or ("withdrawal" in rt and "physician" not in rt))
            is_ltfu = ("lost to follow" in rt)
            if is_ae:
                has_ae_row = True
            if is_wd:
                has_wd_row = True
            if is_ltfu:
                has_ltfu_row = True
            for r in dr.get("reasons", []):
                gid = r["groupId"]
                try:
                    v = int(r["numSubjects"])
                except Exception:
                    continue
                if is_ae:
                    if gid in exp_ids: ae_e += v
                    elif gid in ctrl_ids: ae_c += v
                elif is_wd:
                    if gid in exp_ids: wd_e += v
                    elif gid in ctrl_ids: wd_c += v
                elif is_ltfu:
                    if gid in exp_ids: ltfu_e += v
                    elif gid in ctrl_ids: ltfu_c += v
        if not (has_ae_row or has_wd_row):
            continue

        p_ae_e = min(1.0, ae_e / n_e) if has_ae_row else np.nan
        p_ae_c = min(1.0, ae_c / n_c) if has_ae_row else np.nan
        p_wd_e = min(1.0, wd_e / n_e) if has_wd_row else np.nan
        p_wd_c = min(1.0, wd_c / n_c) if has_wd_row else np.nan
        p_ltfu_e = min(1.0, ltfu_e / n_e) if has_ltfu_row else np.nan
        p_ltfu_c = min(1.0, ltfu_c / n_c) if has_ltfu_row else np.nan
        diff_ae = (p_ae_e - p_ae_c) if has_ae_row else np.nan
        diff_wd = (p_wd_e - p_wd_c) if has_wd_row else np.nan
        diff_ltfu = (p_ltfu_e - p_ltfu_c) if has_ltfu_row else np.nan
        observed_flow = []
        if has_ae_row:
            observed_flow.append(diff_ae)
        if has_wd_row:
            observed_flow.append(diff_wd)
        if has_ltfu_row:
            observed_flow.append(diff_ltfu)
        diff_nonadmin = float(np.sum(observed_flow)) if observed_flow else np.nan

        # Attach surrogate HR if available (from unified master or ct_surr_only)
        surr_hr = surr_lo = surr_hi = None
        if nct in unified_pairs:
            u = unified_pairs[nct]
            surr_hr, surr_lo, surr_hi = u["surr_hr"], u["surr_lo"], u["surr_hi"]
        else:
            m_so = [x for x in ct_surr_only if x["nctId"] == nct]
            if m_so:
                surr_hr, surr_lo, surr_hi = m_so[0]["surr_hr"], m_so[0]["surr_lo"], m_so[0]["surr_hi"]

        subtype = classify_subtype_ctgov(s)
        setting = classify_setting_ctgov(s)
        intrs = "; ".join(a.get("name", "") for a in ps.get("armsInterventionsModule", {}).get("interventions", []))
        drug_class = classify_drug_class(title + " " + intrs)
        pc_yr = parse_year(ps.get("statusModule", {}).get("primaryCompletionDateStruct", {}).get("date"))

        # Primary bound uses only posted withdrawal and loss-to-follow-up rows.
        # A missing row is not a zero. Adverse-event discontinuation is not endpoint censoring.
        # The 25% / 10% specification is an uncalibrated sensitivity and is computed only when
        # both the withdrawal and adverse-event rows were actually posted.
        wd_parts = []
        if has_wd_row:
            wd_parts.append(diff_wd)
        if has_ltfu_row:
            wd_parts.append(diff_ltfu)
        delta_c_wd_only = max(0.0, float(np.sum(wd_parts))) if wd_parts else np.nan
        if np.isfinite(delta_c_wd_only) and has_ae_row and has_wd_row:
            delta_c_tight = min(delta_c_wd_only + 0.25 * max(0.0, diff_ae), 0.10)
            delta_c_mod = min(delta_c_wd_only + 0.50 * max(0.0, diff_ae), 0.15)
            delta_c_unbounded = max(0.0, delta_c_wd_only + diff_ae)
        else:
            delta_c_tight = np.nan
            delta_c_mod = np.nan
            delta_c_unbounded = np.nan

        def calc_lambda_star(hr, hi, dc):
            if hr is None or hi is None or not np.isfinite(hr) or not np.isfinite(hi) or hr >= 1.0 or hi >= 1.0:
                return None, None
            if dc is None or not np.isfinite(dc):
                return None, None
            if dc <= 1e-6:
                return float("inf"), float("inf")
            lam_sig = 1.0 + (1.0 / hi - 1.0) / dc
            lam_null = 1.0 + (1.0 / hr - 1.0) / dc
            return float(lam_sig), float(lam_null)

        is_surr_pos = bool(surr_hr is not None and surr_hi is not None and surr_hr < 1.0 and surr_hi < 1.0)
        ls_tight, ln_tight = calc_lambda_star(surr_hr, surr_hi, delta_c_tight)
        ls_wd, ln_wd = calc_lambda_star(surr_hr, surr_hi, delta_c_wd_only)
        ls_mod, ln_mod = calc_lambda_star(surr_hr, surr_hi, delta_c_mod)
        ls_unb, ln_unb = calc_lambda_star(surr_hr, surr_hi, delta_c_unbounded)

        pf_rows.append({
            "nctId": nct, "trialName": acronym or title[:45],
            "masking_binary": mask_bin, "masking": mask,
            "subtype": subtype, "setting": setting, "drug_class": drug_class,
            "primary_completion_year": pc_yr,
            "n_exp": n_e, "n_ctrl": n_c, "n_total": n_e + n_c,
            "has_ae_row": has_ae_row, "has_wd_row": has_wd_row, "has_ltfu_row": has_ltfu_row,
            "p_ae_exp": p_ae_e, "p_ae_ctrl": p_ae_c, "diff_ae": diff_ae,
            "p_wd_exp": p_wd_e, "p_wd_ctrl": p_wd_c, "diff_wd": diff_wd,
            "p_ltfu_exp": p_ltfu_e, "p_ltfu_ctrl": p_ltfu_c, "diff_ltfu": diff_ltfu,
            "diff_nonadmin": diff_nonadmin,
            "surr_hr": surr_hr, "surr_lo": surr_lo, "surr_hi": surr_hi,
            "is_surr_pos": is_surr_pos,
            "delta_c_wd_only": delta_c_wd_only,
            "delta_c_tight": delta_c_tight,
            "delta_c_mod": delta_c_mod,
            "delta_c_unbounded": delta_c_unbounded,
            "lambda_sig_tight": ls_tight,
            "lambda_null_tight": ln_tight,
            "lambda_sig_wd_only": ls_wd,
            "lambda_sig_mod": ls_mod,
            "lambda_sig_unbounded": ls_unb,
        })

    df_pf = pd.DataFrame(pf_rows)
    df_pf.to_csv(RES_DIR / "module2_participant_flow_censoring_audit.csv", index=False)

    df_open = df_pf[df_pf["masking_binary"] == "Open-Label"]
    df_blind = df_pf[df_pf["masking_binary"] == "Blinded"]
    df_ae_open = df_open[df_open["has_ae_row"]]
    df_ae_blind = df_blind[df_blind["has_ae_row"]]
    df_wd_open = df_open[df_open["has_wd_row"]]
    df_wd_blind = df_blind[df_blind["has_wd_row"]]

    # Surrogate-positive tipping point summary
    df_sp = df_pf[df_pf["is_surr_pos"]].copy()
    def fragility_counts(col):
        vals = pd.to_numeric(df_sp[col], errors="coerce").to_numpy(dtype=float)
        n = max(1, len(vals))
        finite = np.isfinite(vals)
        immune = np.isposinf(vals)
        missing = ~(finite | immune)
        frag2 = int(np.sum(finite & (vals <= 2.0)))
        sens4 = int(np.sum(finite & (vals > 2.0) & (vals <= 4.0)))
        rob = int(np.sum(finite & (vals > 4.0)))
        fin = vals[finite]
        return {
            "n_surr_pos": int(len(df_sp)),
            "fragile_le_2": frag2,
            "fragile_le_2_pct": float(100.0 * frag2 / n),
            "sensitive_2_to_4": sens4,
            "sensitive_le_4_total": frag2 + sens4,
            "sensitive_le_4_pct": float(100.0 * (frag2 + sens4) / n),
            "robust_gt_4": rob,
            "immune_no_exp_excess": int(immune.sum()),
            "not_estimable": int(missing.sum()),
            "not_estimable_pct": float(100.0 * missing.sum() / n),
            "median_finite_lambda_sig": float(np.median(fin)) if len(fin) else None,
            "iqr_finite_lambda_sig": [float(np.percentile(fin, 25)), float(np.percentile(fin, 75))] if len(fin) else None,
        }

    mod2 = {
        "n_trials_parsed": int(len(df_pf)),
        "n_open_label": int(len(df_open)),
        "n_blinded": int(len(df_blind)),
        "n_patients_parsed": int(df_pf["n_total"].sum()),
        "bound_definition": (
            "The primary tipping-point bound uses posted consent-withdrawal and loss-to-follow-up "
            "differences only. A category that was not reported is not entered as zero. "
            "Adverse-event treatment discontinuation is not treated as radiographic or invasive-disease "
            "censoring. A 25 percent share of the adverse-event imbalance, capped at 10 percent, is "
            "reported only as an uncalibrated sensitivity and only when both rows were posted."
        ),
        "surr_pos_n": int(len(df_sp)),
        "surr_pos_wd_row_missing_n": int((~df_sp["has_wd_row"]).sum()) if len(df_sp) else 0,
        "surr_pos_ae_row_missing_n": int((~df_sp["has_ae_row"]).sum()) if len(df_sp) else 0,
        "surr_pos_ltfu_row_missing_n": int((~df_sp["has_ltfu_row"]).sum()) if len(df_sp) else 0,
        "ae_discontinuation": {
            "n_open": int(len(df_ae_open)),
            "n_blind": int(len(df_ae_blind)),
            "open_exp_mean_pct": float(100.0 * df_ae_open["p_ae_exp"].mean()),
            "open_ctrl_mean_pct": float(100.0 * df_ae_open["p_ae_ctrl"].mean()),
            "open_diff_mean_pct": float(100.0 * df_ae_open["diff_ae"].mean()),
            "open_diff_median_pct": float(100.0 * df_ae_open["diff_ae"].median()),
            "blind_exp_mean_pct": float(100.0 * df_ae_blind["p_ae_exp"].mean()),
            "blind_ctrl_mean_pct": float(100.0 * df_ae_blind["p_ae_ctrl"].mean()),
            "blind_diff_mean_pct": float(100.0 * df_ae_blind["diff_ae"].mean()),
            "blind_diff_median_pct": float(100.0 * df_ae_blind["diff_ae"].median()),
            "mwu_diff_p": float(stats.mannwhitneyu(df_ae_open["diff_ae"], df_ae_blind["diff_ae"]).pvalue),
            "open_abs_diff_ge5pct_n": int((df_ae_open["diff_ae"].abs() >= 0.05).sum()),
            "blind_abs_diff_ge5pct_n": int((df_ae_blind["diff_ae"].abs() >= 0.05).sum()),
        },
        "consent_withdrawal": {
            "n_open": int(len(df_wd_open)),
            "n_blind": int(len(df_wd_blind)),
            "open_exp_mean_pct": float(100.0 * df_wd_open["p_wd_exp"].mean()),
            "open_ctrl_mean_pct": float(100.0 * df_wd_open["p_wd_ctrl"].mean()),
            "open_diff_mean_pct": float(100.0 * df_wd_open["diff_wd"].mean()),
            "open_diff_median_pct": float(100.0 * df_wd_open["diff_wd"].median()),
            "open_abs_diff_mean_pct": float(100.0 * df_wd_open["diff_wd"].abs().mean()),
            "open_ctrl_exceeds_exp_n": int((df_wd_open["diff_wd"] < 0).sum()),
            "open_ctrl_exceeds_exp_pct": float(100.0 * (df_wd_open["diff_wd"] < 0).mean()),
            "open_abs_diff_ge5pct_n": int((df_wd_open["diff_wd"].abs() >= 0.05).sum()),
            "open_abs_diff_ge5pct_pct": float(100.0 * (df_wd_open["diff_wd"].abs() >= 0.05).mean()),
            "blind_exp_mean_pct": float(100.0 * df_wd_blind["p_wd_exp"].mean()),
            "blind_ctrl_mean_pct": float(100.0 * df_wd_blind["p_wd_ctrl"].mean()),
            "blind_diff_mean_pct": float(100.0 * df_wd_blind["diff_wd"].mean()),
            "blind_diff_median_pct": float(100.0 * df_wd_blind["diff_wd"].median()),
            "blind_abs_diff_mean_pct": float(100.0 * df_wd_blind["diff_wd"].abs().mean()),
            "blind_ctrl_exceeds_exp_n": int((df_wd_blind["diff_wd"] < 0).sum()),
            "blind_ctrl_exceeds_exp_pct": float(100.0 * (df_wd_blind["diff_wd"] < 0).mean()),
            "blind_abs_diff_ge5pct_n": int((df_wd_blind["diff_wd"].abs() >= 0.05).sum()),
            "blind_abs_diff_ge5pct_pct": float(100.0 * (df_wd_blind["diff_wd"].abs() >= 0.05).mean()),
            "mwu_directional_diff_p": float(stats.mannwhitneyu(df_wd_open["diff_wd"], df_wd_blind["diff_wd"]).pvalue),
            "mwu_abs_diff_p": float(stats.mannwhitneyu(df_wd_open["diff_wd"].abs(), df_wd_blind["diff_wd"].abs()).pvalue),
            "fisher_ctrl_exceeds_p": float(stats.fisher_exact([
                [int((df_wd_open["diff_wd"] < 0).sum()), int((df_wd_open["diff_wd"] >= 0).sum())],
                [int((df_wd_blind["diff_wd"] < 0).sum()), int((df_wd_blind["diff_wd"] >= 0).sum())],
            ]).pvalue),
            "fisher_ge5pct_p": float(stats.fisher_exact([
                [int((df_wd_open["diff_wd"].abs() >= 0.05).sum()), int((df_wd_open["diff_wd"].abs() < 0.05).sum())],
                [int((df_wd_blind["diff_wd"].abs() >= 0.05).sum()), int((df_wd_blind["diff_wd"].abs() < 0.05).sum())],
            ]).pvalue),
        },
        "tipping_point_fragility": {
            "primary_tight_bound": fragility_counts("lambda_sig_tight"),
            "wd_only_bound": fragility_counts("lambda_sig_wd_only"),
            "moderate_bound": fragility_counts("lambda_sig_mod"),
            "unbounded_naive_ae_wd": fragility_counts("lambda_sig_unbounded"),
        },
        "top_fragile_trials_tight": df_sp.sort_values("lambda_sig_tight").head(12)[
            ["nctId", "trialName", "masking_binary", "subtype", "setting", "surr_hr", "surr_hi", "diff_ae", "diff_wd", "delta_c_tight", "lambda_sig_tight", "lambda_sig_unbounded"]
        ].to_dict(orient="records"),
    }
    print(f"[4] Module 2 ParticipantFlow: n={mod2['n_trials_parsed']} trials ({mod2['n_open_label']} Open-Label, {mod2['n_blinded']} Blinded)")
    print(f"    Consent WD asymmetry: Open-Label mean={mod2['consent_withdrawal']['open_diff_mean_pct']:.2f}% (Ctrl>Exp {mod2['consent_withdrawal']['open_ctrl_exceeds_exp_pct']:.1f}%, |diff|>=5%: {mod2['consent_withdrawal']['open_abs_diff_ge5pct_pct']:.1f}%) vs Blinded mean={mod2['consent_withdrawal']['blind_diff_mean_pct']:.2f}% (Ctrl>Exp {mod2['consent_withdrawal']['blind_ctrl_exceeds_exp_pct']:.1f}%, |diff|>=5%: {mod2['consent_withdrawal']['blind_abs_diff_ge5pct_pct']:.1f}%), directional p={mod2['consent_withdrawal']['mwu_directional_diff_p']:.4g}, >=5% p={mod2['consent_withdrawal']['fisher_ge5pct_p']:.4g}")
    tp = mod2["tipping_point_fragility"]
    print(f"    Surr-positive tipping-point (k={tp['primary_tight_bound']['n_surr_pos']}): Tight bound lambda*<=2: {tp['primary_tight_bound']['fragile_le_2']} ({tp['primary_tight_bound']['fragile_le_2_pct']:.1f}%), <=4: {tp['primary_tight_bound']['sensitive_le_4_total']} ({tp['primary_tight_bound']['sensitive_le_4_pct']:.1f}%) vs Naive unbounded <=4: {tp['unbounded_naive_ae_wd']['sensitive_le_4_total']} ({tp['unbounded_naive_ae_wd']['sensitive_le_4_pct']:.1f}%)")

    # -------------------------------------------------------------------------
    # MODULE 3: REAL-WORLD CURE-FRACTION / MALLER-ZHOU GATING & BENCHMARK
    # -------------------------------------------------------------------------
    # 3A. SCAN-B Early Breast Cancer
    df_scan_raw = pd.read_excel(RAW_DIR / "validation/scanb_staaf2022_clinical_MOESM2_ESM.xlsx", sheet_name="SCANB.9206")
    fu = df_scan_raw[df_scan_raw["Follow.up.cohort"] == True].copy()
    age_col = [c for c in fu.columns if c.startswith("Age")][0]

    def map_scanb_sub(row):
        cg = str(row.get("ClinGroup", ""))
        if cg in ("ERpHER2nLNn", "ERpHER2nLNp"): return "HR+/HER2-"
        if cg in ("HER2pERp", "HER2pERn"): return "HER2+"
        if cg == "TNBC": return "TNBC"
        er, her2 = row.get("ER"), row.get("HER2")
        if her2 == "Positive": return "HER2+"
        if er == "Positive" and her2 == "Negative": return "HR+/HER2-"
        if er == "Negative" and her2 == "Negative": return "TNBC"
        return "Unknown"

    fu["Subtype"] = fu.apply(map_scanb_sub, axis=1)
    fu["Age_num"] = pd.to_numeric(fu[age_col], errors="coerce")

    def piecewise_hazards_yr(t_yr, ev, windows=[(0, 2), (2, 5), (5, 8), (8, 11)]):
        out = {}
        for a, b in windows:
            py = float(np.clip(t_yr - a, 0.0, b - a).sum())
            k = int(np.sum((ev == 1) & (t_yr > a) & (t_yr <= b)))
            rate = (100.0 * k / py) if py > 0 else None
            out[f"{a}_{b}y"] = {"events": k, "person_years": py, "annual_hazard_pct": rate}
        r_early = out["0_2y"]["annual_hazard_pct"]
        r_late = out["5_8y"]["annual_hazard_pct"]
        out["late_to_early_hazard_ratio"] = (r_late / r_early) if (r_early and r_early > 0 and r_late is not None) else None
        return out

    scanb_res = {
        "total_specimens": int(len(df_scan_raw)),
        "unique_patients_all": int(df_scan_raw["Patient"].nunique()),
        "canonical_followup_cohort_n": int(len(fu)),
        "canonical_unique_patients": int(fu["Patient"].nunique()),
        "rfi_available_n": int(fu["RFi_days"].notna().sum()),
        "rfi_events": int(fu["RFi_event"].sum()),
        "drfi_available_n": int(fu["DRFi_days"].notna().sum()),
        "drfi_events": int(fu["DRFi_event"].sum()),
        "os_available_n": int(fu["OS_days"].notna().sum()),
        "os_events": int(fu["OS_event"].sum()),
        "by_subtype": {},
        "by_clingroup_rfi": {},
        "by_age_hr_pos_os_vs_rfi": {},
    }

    for sub in ["HR+/HER2-", "HER2+", "TNBC"]:
        scanb_res["by_subtype"][sub] = {}
        for ep, tcol, ecol in [("RFi", "RFi_days", "RFi_event"), ("DRFi", "DRFi_days", "DRFi_event"), ("OS", "OS_days", "OS_event")]:
            d = fu[(fu["Subtype"] == sub) & fu[tcol].notna() & fu[ecol].notna()]
            t_yr = d[tcol].values / 365.25
            t_mo = d[tcol].values / 30.4375
            ev = d[ecol].values.astype(int)
            mz = maller_zhou_and_mixture_cure(t_yr, ev, time_unit="years")
            kmf = KaplanMeierFitter().fit(t_yr, ev)
            rmst_60 = compute_rmst(t_mo, ev, 60.0)
            rmst_96 = compute_rmst(t_mo, ev, 96.0)
            hz = piecewise_hazards_yr(t_yr, ev)
            scanb_res["by_subtype"][sub][ep] = {
                **mz,
                "s_3y": float(kmf.predict(3.0)),
                "s_5y": float(kmf.predict(5.0)),
                "s_8y": float(kmf.predict(8.0)),
                "s_10y": float(kmf.predict(10.0)),
                "drop_5y_to_10y_pct": float(100.0 * (kmf.predict(5.0) - kmf.predict(10.0))),
                "rmst_60m": rmst_60,
                "rmst_96m": rmst_96,
                "piecewise_hazards": hz,
            }

    for cg in ["ERpHER2nLNn", "ERpHER2nLNp", "HER2pERp", "HER2pERn", "TNBC"]:
        d = fu[(fu["ClinGroup"] == cg) & fu["RFi_days"].notna() & fu["RFi_event"].notna()]
        t_yr = d["RFi_days"].values / 365.25
        t_mo = d["RFi_days"].values / 30.4375
        ev = d["RFi_event"].values.astype(int)
        mz = maller_zhou_and_mixture_cure(t_yr, ev, time_unit="years")
        kmf = KaplanMeierFitter().fit(t_yr, ev)
        rmst_60 = compute_rmst(t_mo, ev, 60.0)
        hz = piecewise_hazards_yr(t_yr, ev)
        scanb_res["by_clingroup_rfi"][cg] = {
            **mz,
            "s_3y": float(kmf.predict(3.0)),
            "s_5y": float(kmf.predict(5.0)),
            "s_6y": float(kmf.predict(6.0)),
            "s_7y": float(kmf.predict(7.0)),
            "s_8y": float(kmf.predict(8.0)),
            "s_10y": float(kmf.predict(10.0)),
            "rmst_60m": rmst_60,
            "piecewise_hazards": hz,
        }

    # Age-stratified HR+/HER2-. Separate OS and RFi denominators are retained for description.
    # The mortality contrast uses the intersection with both endpoints, plus an Aalen-Johansen
    # cumulative incidence of death without a recorded recurrence.
    for label, cond in [
        ("Age <65", fu["Age_num"] < 65),
        ("Age 65-74", (fu["Age_num"] >= 65) & (fu["Age_num"] < 75)),
        ("Age >=75", fu["Age_num"] >= 75),
    ]:
        base = fu[(fu["Subtype"] == "HR+/HER2-") & cond]
        d_os = base[base["OS_days"].notna() & base["OS_event"].notna()]
        d_rf = base[base["RFi_days"].notna() & base["RFi_event"].notna()]
        both = base[
            base["OS_days"].notna() & base["OS_event"].notna()
            & base["RFi_days"].notna() & base["RFi_event"].notna()
        ].copy()
        km_os = KaplanMeierFitter().fit(d_os["OS_days"].values / 365.25, d_os["OS_event"].values.astype(int))
        km_rf = KaplanMeierFitter().fit(d_rf["RFi_days"].values / 365.25, d_rf["RFi_event"].values.astype(int))
        km_os_b = KaplanMeierFitter().fit(both["OS_days"].values / 365.25, both["OS_event"].values.astype(int))
        km_rf_b = KaplanMeierFitter().fit(both["RFi_days"].values / 365.25, both["RFi_event"].values.astype(int))
        cause = np.zeros(len(both), dtype=int)
        ctime = np.zeros(len(both), dtype=float)
        for i, (_, row) in enumerate(both.iterrows()):
            rfi_t = float(row["RFi_days"]) / 365.25
            os_t = float(row["OS_days"]) / 365.25
            rfi_e = int(row["RFi_event"])
            os_e = int(row["OS_event"])
            if rfi_e == 1 and (os_e == 0 or rfi_t <= os_t + 1e-8):
                ctime[i], cause[i] = rfi_t, 1
            elif os_e == 1:
                ctime[i], cause[i] = os_t, 2
            else:
                ctime[i], cause[i] = max(os_t, 1e-6), 0
        cif5 = aalen_johansen_cif(ctime, cause, 5.0)
        cif8 = aalen_johansen_cif(ctime, cause, 8.0)
        os5_b = float(km_os_b.predict(5.0))
        rf5_b = float(km_rf_b.predict(5.0))
        os8_b = float(km_os_b.predict(8.0))
        rf8_b = float(km_rf_b.predict(8.0))
        scanb_res["by_age_hr_pos_os_vs_rfi"][label] = {
            "n_os": int(len(d_os)), "os_events": int(d_os["OS_event"].sum()),
            "os_5y": float(km_os.predict(5.0)), "os_8y": float(km_os.predict(8.0)),
            "n_rfi": int(len(d_rf)), "rfi_events": int(d_rf["RFi_event"].sum()),
            "rfi_5y": float(km_rf.predict(5.0)), "rfi_8y": float(km_rf.predict(8.0)),
            "n_paired": int(len(both)),
            "paired_os_events": int(both["OS_event"].sum()),
            "paired_rfi_events": int(both["RFi_event"].sum()),
            "paired_os_5y": os5_b, "paired_rfi_5y": rf5_b,
            "paired_os_8y": os8_b, "paired_rfi_8y": rf8_b,
            "paired_km_failure_gap_5y": float(rf5_b - os5_b),
            "paired_km_failure_gap_8y": float(rf8_b - os8_b),
            "cif_death_without_rfi_5y": cif5["cif_death_without_recurrence"],
            "cif_death_without_rfi_8y": cif8["cif_death_without_recurrence"],
            "cif_recurrence_5y": cif5["cif_recurrence"],
            "cif_recurrence_8y": cif8["cif_recurrence"],
        }

    # 3B. MSK-CHORD Metastatic Breast Cancer
    p_msk = pd.read_csv(RAW_DIR / "validation/msk_chord_2024_breast_clinical_patient.tsv", sep="\t", comment="#")
    s_msk = pd.read_csv(RAW_DIR / "validation/msk_chord_2024_breast_clinical_sample.tsv", sep="\t", comment="#")
    m_msk = p_msk.merge(s_msk, on="PATIENT_ID", how="left")
    m_msk["event"] = (m_msk["OS_STATUS"] == "1:DECEASED").astype(int)

    def map_msk_sub(r):
        if r["HER2"] == "Yes": return "HER2+"
        if r["HR"] == "Yes" and r["HER2"] == "No": return "HR+/HER2-"
        if r["HR"] == "No" and r["HER2"] == "No": return "TNBC"
        return "Unknown"

    m_msk["Subtype"] = m_msk.apply(map_msk_sub, axis=1)
    m_met = m_msk[(m_msk["SAMPLE_TYPE"] == "Metastasis") & m_msk["OS_MONTHS"].notna() & (m_msk["OS_MONTHS"] > 0)].copy()
    m_st4 = m_msk[(m_msk["STAGE_HIGHEST_RECORDED"] == "Stage 4") & m_msk["OS_MONTHS"].notna() & (m_msk["OS_MONTHS"] > 0)].copy()

    msk_res = {
        "total_unique_patients": int(p_msk["PATIENT_ID"].nunique()),
        "total_os_deaths": int((p_msk["OS_STATUS"] == "1:DECEASED").sum()),
        "metastatic_t0_n": int(len(m_met)),
        "metastatic_t0_deaths": int(m_met["event"].sum()),
        "stage4_sens_n": int(len(m_st4)),
        "stage4_sens_deaths": int(m_st4["event"].sum()),
        "metastatic_by_subtype": {},
        "stage4_sens_by_subtype": {},
        "metastatic_by_age": {},
    }

    for sub in ["HR+/HER2-", "HER2+", "TNBC"]:
        for key_out, df_use in [("metastatic_by_subtype", m_met), ("stage4_sens_by_subtype", m_st4)]:
            d = df_use[df_use["Subtype"] == sub]
            t_mo = d["OS_MONTHS"].values
            ev = d["event"].values
            kmf = KaplanMeierFitter().fit(t_mo, ev)
            med = float(kmf.median_survival_time_) if np.isfinite(kmf.median_survival_time_) else None
            # 95% CI of median survival via lifelines utils
            from lifelines.utils import median_survival_times
            med_ci = median_survival_times(kmf.confidence_interval_)
            med_lo = float(med_ci.iloc[0, 0]) if np.isfinite(med_ci.iloc[0, 0]) else None
            med_hi = float(med_ci.iloc[0, 1]) if np.isfinite(med_ci.iloc[0, 1]) else None
            mz = maller_zhou_and_mixture_cure(t_mo, ev, time_unit="months")
            r24 = compute_rmst(t_mo, ev, 24.0)
            r36 = compute_rmst(t_mo, ev, 36.0)
            msk_res[key_out][sub] = {
                **mz,
                "median_os_mo": med,
                "median_os_ci_lo": med_lo,
                "median_os_ci_hi": med_hi,
                "s_12m": float(kmf.predict(12.0)),
                "s_24m": float(kmf.predict(24.0)),
                "s_36m": float(kmf.predict(36.0)),
                "s_60m": float(kmf.predict(60.0)),
                "rmst_24m": r24,
                "rmst_36m": r36,
            }

    # Note: CURRENT_AGE_DEID in MSK-CHORD is age at last contact/death (post-baseline), NOT baseline age at T0.
    # To strictly prevent immortal-time bias, MSK-CHORD survival is NOT stratified by CURRENT_AGE_DEID.
    msk_res["time_zero_note"] = "Strictly anchored at MSK-IMPACT sequencing T0 (SAMPLE_TYPE=='Metastasis'); CURRENT_AGE_DEID excluded from survival stratification to avoid post-baseline immortal-time bias."

    # 3C. Efficacy-Effectiveness Benchmark: Trial Control Arms (ESMO-MCBS v2.0) vs Real-World (SCAN-B / MSK-CHORD)
    # Metastatic: compare ESMO-MCBS v2.0 metastatic control-arm median OS vs MSK-CHORD real-world median OS by subtype!
    ee_met = {}
    for sub in ["HR+/HER2-", "HER2+", "TNBC"]:
        sub_esmo = df_esmo[(df_esmo["setting"] == "Metastatic") & (df_esmo["subtype"] == sub) & df_esmo["os_ctrl_mo"].notna()]
        rw_med = msk_res["metastatic_by_subtype"][sub]["median_os_mo"]
        rw_s24 = msk_res["metastatic_by_subtype"][sub]["s_24m"]
        rw_s36 = msk_res["metastatic_by_subtype"][sub]["s_36m"]
        # Also first-line modern HR+/HER2- CDK4/6i trials specifically
        trials_list = sub_esmo[["trialName", "testedAgent", "os_ctrl_mo", "os_gain_mo", "os_hr", "surr_hr", "esmo_grade", "nnt_os_24"]].to_dict(orient="records")
        # Real-world projected NNT applying median OS HR from ESMO trials to real-world 24m/36m baseline survival
        med_os_hr = float(sub_esmo["os_hr"].dropna().median()) if sub_esmo["os_hr"].notna().any() else None
        rw_nnt_24 = (1.0 / (rw_s24 ** med_os_hr - rw_s24)) if (med_os_hr and med_os_hr < 1.0) else None
        rw_nnt_36 = (1.0 / (rw_s36 ** med_os_hr - rw_s36)) if (med_os_hr and med_os_hr < 1.0) else None
        ee_met[sub] = {
            "n_esmo_trials_with_ctrl_os": int(len(sub_esmo)),
            "rct_ctrl_median_os_median": float(sub_esmo["os_ctrl_mo"].median()) if len(sub_esmo) else None,
            "rct_ctrl_median_os_max": float(sub_esmo["os_ctrl_mo"].max()) if len(sub_esmo) else None,
            "rct_ctrl_median_os_min": float(sub_esmo["os_ctrl_mo"].min()) if len(sub_esmo) else None,
            "rw_msk_median_os": rw_med,
            "rw_msk_s24": rw_s24,
            "rw_msk_s36": rw_s36,
            "median_esmo_os_hr": med_os_hr,
            "rw_projected_nnt_24m": rw_nnt_24,
            "rw_projected_nnt_36m": rw_nnt_36,
            "trials": trials_list,
        }

    # Early Curative Benchmark: Compare ESMO-MCBS v2.0 Curative Trials (10 Form 1a trials) vs SCAN-B Real-World Baseline Risk & NNT!
    cur_esmo = df_esmo[df_esmo["setting"] == "Early"].copy()
    ee_early = []
    for _, r in cur_esmo.iterrows():
        sub = r["subtype"]
        tname = str(r["trialName"] or "")
        # Map to matched SCAN-B stratum
        if sub == "HR+/HER2-" and ("monarchE" in tname or "NATALEE" in tname):
            rw_key, rw_s5 = "ERpHER2nLNp", scanb_res["by_clingroup_rfi"]["ERpHER2nLNp"]["s_5y"]
            rw_s3 = scanb_res["by_clingroup_rfi"]["ERpHER2nLNp"]["s_3y"]
            rw_all_s5 = scanb_res["by_subtype"]["HR+/HER2-"]["RFi"]["s_5y"]
            transportable = True
            transport_note = "node-positive HR-positive HER2-negative stratum"
        elif sub == "HER2+":
            rw_key, rw_s5 = "HER2+", scanb_res["by_subtype"]["HER2+"]["RFi"]["s_5y"]
            rw_s3 = scanb_res["by_subtype"]["HER2+"]["RFi"]["s_3y"]
            rw_all_s5 = rw_s5
            transportable = True
            transport_note = "matched clinical HER2-positive stratum"
        elif sub == "TNBC":
            rw_key, rw_s5 = "TNBC", scanb_res["by_subtype"]["TNBC"]["RFi"]["s_5y"]
            rw_s3 = scanb_res["by_subtype"]["TNBC"]["RFi"]["s_3y"]
            rw_all_s5 = rw_s5
            transportable = True
            transport_note = "matched_clinical_subtype"
        elif "BRCA" in sub.upper() or "gBRCA" in sub or "brca" in tname.lower():
            rw_key, rw_s5, rw_s3, rw_all_s5 = None, None, None, None
            transportable = False
            transport_note = "germline BRCA eligibility is not recorded in SCAN-B, so the unselected HR-positive cohort is not used as a transport target"
        else:
            rw_key, rw_s5, rw_s3, rw_all_s5 = None, None, None, None
            transportable = False
            transport_note = "no aligned SCAN-B eligibility stratum"
        hr_surr = r["surr_hr"]
        rct_nnt = r["nnt_surr"]
        rw_arr_5y = (rw_s5 ** hr_surr - rw_s5) if (transportable and hr_surr and rw_s5 and hr_surr < 1.0) else None
        rw_nnt_5y = (1.0 / rw_arr_5y) if (rw_arr_5y and rw_arr_5y > 0.001) else None
        rw_all_arr_5y = (rw_all_s5 ** hr_surr - rw_all_s5) if (transportable and hr_surr and rw_all_s5 and hr_surr < 1.0) else None
        rw_all_nnt_5y = (1.0 / rw_all_arr_5y) if (rw_all_arr_5y and rw_all_arr_5y > 0.001) else None
        ee_early.append({
            "trialName": tname, "nctId": r["nctId"], "testedAgent": r["testedAgent"],
            "subtype": sub, "esmo_grade": r["esmo_grade"], "esmo_scb": bool(r["esmo_scb"]),
            "surr_hr": hr_surr, "os_hr": r["os_hr"],
            "rct_dfs_ctrl_pct": r["dfs_ctrl_pct"], "rct_dfs_gain_pct": r["dfs_gain_pct"], "rct_nnt": rct_nnt,
            "transportable": bool(transportable),
            "transport_note": transport_note,
            "rw_scanb_stratum": rw_key, "rw_scanb_rfi_3y": rw_s3, "rw_scanb_rfi_5y": rw_s5,
            "rw_projected_arr_5y": rw_arr_5y, "rw_projected_nnt_5y": rw_nnt_5y,
            "rw_unselected_sub_nnt_5y": rw_all_nnt_5y,
        })

    # 3D. Regulatory Triangulation (FDA Drugs@FDA + EU EMA EPAR + ESMO-MCBS v2.0)
    bc_ema_onco = [
        r for r in ema_all
        if str(r.get("category", "")).lower() == "human"
        and "breast" in (str(r.get("therapeutic_indication", "")) + " " + str(r.get("therapeutic_area_mesh", ""))).lower()
        and (
            str(r.get("atc_code_human", "")).startswith(("L01", "L02"))
            or "antineoplastic" in str(r.get("pharmacotherapeutic_group_human", "")).lower()
            or "endocrine" in str(r.get("pharmacotherapeutic_group_human", "")).lower()
        )
    ]
    bc_ema_orig = [
        r for r in bc_ema_onco
        if str(r.get("biosimilar", "")).lower() != "yes" and str(r.get("generic", "")).lower() != "yes"
    ]
    ema_status_cnt = Counter(r.get("medicine_status") for r in bc_ema_orig)
    ema_modern_auth = [
        r for r in bc_ema_orig
        if r.get("medicine_status") == "Authorised"
        and (parse_year(r.get("marketing_authorisation_date")) or 0) >= 2018
    ]
    ema_cond_cnt = sum(1 for r in bc_ema_orig if str(r.get("conditional_approval", "")).lower() == "yes")
    ema_refused_withdrawn = [
        {"name": r.get("name_of_medicine"), "substance": r.get("active_substance"), "status": r.get("medicine_status")}
        for r in bc_ema_orig if r.get("medicine_status") in ("Refused", "Application withdrawn", "Withdrawn")
    ]

    esmo_modern = df_esmo[df_esmo["modern_2018_plus"]]
    esmo_pre = df_esmo[~df_esmo["modern_2018_plus"]]
    esmo_cur = df_esmo[df_esmo["setting"] == "Early"]
    esmo_noncur = df_esmo[df_esmo["setting"] == "Metastatic"]

    reg_tri = {
        "fda_modern_breast_drugs_verified": len(fda_drugs),
        "fda_drug_names": sorted(list(fda_drugs.keys())),
        "ema_total_breast_oncology_records": len(bc_ema_onco),
        "ema_originator_breast_medicines": len(bc_ema_orig),
        "ema_originator_status": dict(ema_status_cnt),
        "ema_originator_authorised_2018_plus": len(ema_modern_auth),
        "ema_conditional_approvals": ema_cond_cnt,
        "ema_refused_or_withdrawn": ema_refused_withdrawn,
        "esmo_total_breast_scorecards": int(len(df_esmo)),
        "esmo_unique_ncts": int(df_esmo["nctId"].replace("", np.nan).dropna().nunique()),
        "esmo_modern_2018_plus_n": int(len(esmo_modern)),
        "esmo_pre_2018_n": int(len(esmo_pre)),
        "esmo_curative_n": int(len(esmo_cur)),
        "esmo_curative_scb_n": int(esmo_cur["esmo_scb"].sum()),
        "esmo_curative_scb_pct": float(100.0 * esmo_cur["esmo_scb"].mean()),
        "esmo_curative_grades": Counter(esmo_cur["esmo_grade"]).most_common(),
        "esmo_noncurative_n": int(len(esmo_noncur)),
        "esmo_noncurative_scb_n": int(esmo_noncur["esmo_scb"].sum()),
        "esmo_noncurative_scb_pct": float(100.0 * esmo_noncur["esmo_scb"].mean()),
        "esmo_noncurative_grades": Counter(esmo_noncur["esmo_grade"]).most_common(),
        "esmo_curative_vs_noncurative_scb_fisher_p": float(stats.fisher_exact([
            [int(esmo_cur["esmo_scb"].sum()), int((~esmo_cur["esmo_scb"]).sum())],
            [int(esmo_noncur["esmo_scb"].sum()), int((~esmo_noncur["esmo_scb"]).sum())],
        ]).pvalue),
        "esmo_modern_scb_pct": float(100.0 * esmo_modern["esmo_scb"].mean()),
        "esmo_pre_scb_pct": float(100.0 * esmo_pre["esmo_scb"].mean()),
        "esmo_modern_immature_os_n": int(esmo_modern["os_immature"].sum()),
        "esmo_modern_immature_os_pct": float(100.0 * esmo_modern["os_immature"].mean()),
        "esmo_pre_immature_os_n": int(esmo_pre["os_immature"].sum()),
        "esmo_pre_immature_os_pct": float(100.0 * esmo_pre["os_immature"].mean()),
        "esmo_immature_os_era_fisher_p": float(stats.fisher_exact([
            [int(esmo_modern["os_immature"].sum()), int((~esmo_modern["os_immature"]).sum())],
            [int(esmo_pre["os_immature"].sum()), int((~esmo_pre["os_immature"]).sum())],
        ]).pvalue),
        "esmo_scb_by_subtype": {
            sub: {
                "n": int(len(g)),
                "scb_n": int(g["esmo_scb"].sum()),
                "scb_pct": float(100.0 * g["esmo_scb"].mean()),
                "immature_os_n": int(g["os_immature"].sum()),
                "immature_os_pct": float(100.0 * g["os_immature"].mean()),
            }
            for sub, g in df_esmo.groupby("subtype")
        },
        "esmo_scb_by_os_maturity": {
            "mature_os_positive": {
                "n": int(((~df_esmo["os_immature"]) & df_esmo["os_hr"].notna() & (df_esmo["os_hi"].fillna(1.0) < 1.0)).sum()),
                "scb_n": int((((~df_esmo["os_immature"]) & df_esmo["os_hr"].notna() & (df_esmo["os_hi"].fillna(1.0) < 1.0)) & df_esmo["esmo_scb"]).sum()),
            },
            "immature_or_ns_os": {
                "n": int((df_esmo["os_immature"] | df_esmo["os_hr"].isna() | (df_esmo["os_hi"].fillna(1.0) >= 1.0)).sum()),
                "scb_n": int(((df_esmo["os_immature"] | df_esmo["os_hr"].isna() | (df_esmo["os_hi"].fillna(1.0) >= 1.0)) & df_esmo["esmo_scb"]).sum()),
            },
        },
    }

    # Assemble frozen master_results.json
    master = {
        "metadata": {
            "topic_id": "study",
            "article_dir": "Study IPD",
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "seed": SEED,
            "runtime_sec": round(time.time() - t0, 2),
        },
        "census": {
            "ctgov_phase3_breast_total": ct_all_n,
            "ctgov_phase3_started_2018_plus": ct_all_2018_plus,
            "ctgov_phase3_total_enrollment": ct_all_enrollment,
            "ctgov_with_results": len(ct_full),
            "ctgov_excluded_breakdown": dict(excl_reasons),
            "ctgov_randomized_systemic_rcts": len(sys_rcts),
            "ctgov_systemic_enrollment": int(df_sys["enrollment"].fillna(0).sum()),
            "ctgov_systemic_by_subtype": dict(Counter(df_sys["subtype"])),
            "ctgov_systemic_by_setting": dict(Counter(df_sys["setting"])),
            "ctgov_systemic_by_era": dict(Counter(df_sys["era"])),
            "ctgov_systemic_by_masking": dict(Counter(df_sys["masking_binary"])),
            "ctgov_systemic_by_drug_class": dict(Counter(df_sys["drug_class"])),
            "ctgov_systemic_by_sponsor": dict(Counter(df_sys["sponsor_class"])),
        },
        "module1_surrogacy_attenuation": mod1,
        "module2_censoring_tipping_point": mod2,
        "module3_realworld_cure_and_benchmark": {
            "scanb_early_breast": scanb_res,
            "msk_chord_metastatic": msk_res,
            "efficacy_effectiveness_metastatic": ee_met,
            "efficacy_effectiveness_early": ee_early,
        },
        "regulatory_triangulation": reg_tri,
    }

    out_json = RES_DIR / "master_results.json"
    out_json.write_text(json.dumps(master, indent=2, default=str), encoding="utf-8")
    print("=" * 72)
    print(f"FROZEN {out_json} cleanly in {master['metadata']['runtime_sec']}s!")
    print("=" * 72)

    # Print key regulatory & real-world highlights
    print(f"ESMO-MCBS v2.0 SCB: Curative {reg_tri['esmo_curative_scb_n']}/{reg_tri['esmo_curative_n']} ({reg_tri['esmo_curative_scb_pct']:.1f}%) vs Non-Curative {reg_tri['esmo_noncurative_scb_n']}/{reg_tri['esmo_noncurative_n']} ({reg_tri['esmo_noncurative_scb_pct']:.1f}%), Fisher p={reg_tri['esmo_curative_vs_noncurative_scb_fisher_p']:.4g}")
    print(f"ESMO-MCBS v2.0 Immature OS: Modern 2018-2026 {reg_tri['esmo_modern_immature_os_n']}/{reg_tri['esmo_modern_2018_plus_n']} ({reg_tri['esmo_modern_immature_os_pct']:.1f}%) vs Pre-2018 {reg_tri['esmo_pre_immature_os_n']}/{reg_tri['esmo_pre_2018_n']} ({reg_tri['esmo_pre_immature_os_pct']:.1f}%), Fisher p={reg_tri['esmo_immature_os_era_fisher_p']:.4g}")
    print("SCAN-B Cure Gating (RFi):")
    for sub in ["HR+/HER2-", "HER2+", "TNBC"]:
        d = scanb_res["by_subtype"][sub]["RFi"]
        pi = d["weibull_cure_pi"]
        da = d["delta_aic_cure_vs_noncure"]
        hz = d["piecewise_hazards"]["late_to_early_hazard_ratio"]
        print(f"  {sub:10s}: n={d['n']}, ev={d['events']}, plateau={d['plateau_duration']:.2f}y, MZ_alpha={d['mz_alpha_n']:.4g}, identified={d['cure_fraction_identified']}, pi={pi if pi is None else round(pi, 3)}, dAIC={da if da is None else round(da, 1)}, h(5-8)/h(0-2)={hz if hz is None else round(hz, 2)}")
    print("SCAN-B Cure Gating by ClinGroup (RFi):")
    for cg, d in scanb_res["by_clingroup_rfi"].items():
        pi = d["weibull_cure_pi"]
        da = d["delta_aic_cure_vs_noncure"]
        print(f"  {cg:12s}: n={d['n']}, ev={d['events']}, plateau={d['plateau_duration']:.2f}y, MZ_alpha={d['mz_alpha_n']:.4g} (pass={d['mz_pass_005']}), identified={d['cure_fraction_identified']}, pi={pi if pi is None else round(pi, 3)}, dAIC={da if da is None else round(da, 1)}")
    print("MSK-CHORD Metastatic vs RCT Control OS:")
    for sub, d in ee_met.items():
        print(f"  {sub:10s}: RW MSK medOS={d['rw_msk_median_os']:.1f}m (n={msk_res['metastatic_by_subtype'][sub]['n']}) vs ESMO RCT ctrl medOS={d['rct_ctrl_median_os_median']}m (range {d['rct_ctrl_median_os_min']}-{d['rct_ctrl_median_os_max']}m, k={d['n_esmo_trials_with_ctrl_os']})")


if __name__ == "__main__":
    main()
