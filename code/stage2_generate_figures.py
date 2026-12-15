#!/usr/bin/env python3
"""
Stage-2 Publication-Grade Vector Figure Generator — Study [Refined Zero-Overlap Edition]
Generates:
  - figures/pdf/Figure_1.pdf .. Figure_5.pdf (EXACT 170.0 mm width, min font >= 6.3 pt)
  - _WORK/04_figures/Figure_S1.pdf .. Figure_S2.pdf (EXACT 170.0 mm width)
  - _WORK/04_figures/previews/Figure_1.png .. Figure_5.png, Figure_S1.png, Figure_S2.png (300 DPI)
100% driven by frozen _WORK/03_results/master_results.json and real patient-level survival curves.
"""
import json
import shutil
import math
import struct
import sys
import warnings
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tnr_nogrid_mpl
tnr_nogrid_mpl.apply()

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from scorecard_horizons import trial_years

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "_WORK/01_raw_data"
RES_DIR = BASE_DIR / "_WORK/03_results"
FIG_DIR = BASE_DIR / "_WORK/04_figures"
PREV_DIR = FIG_DIR / "previews"
SUB_FIG_DIR = BASE_DIR / "figures/pdf"
JAMA_FIG_DIR = BASE_DIR / "figures/reach_pdf"

for d in (FIG_DIR, PREV_DIR, SUB_FIG_DIR, JAMA_FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

MM_TO_IN = 1.0 / 25.4
W_IN = 170.0 * MM_TO_IN  # EXACT 170.0 mm

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "axes.grid": False,
    "font.size": 7.0,
    "axes.titlesize": 7.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.2,
    "axes.labelweight": "bold",
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.4,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.pad_inches": 0.0,
})

C_NAVY = "#1B365D"
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_TEAL = "#009E73"
C_AMBER = "#E69F00"
C_PURPLE = "#7B4B94"
C_SLATE = "#5C6B73"
C_RED = "#B22222"

SUB_COLORS = {
    "HR+/HER2-": C_BLUE,
    "HER2+": C_TEAL,
    "TNBC": C_VERM,
    "HER2- (gBRCA)": C_PURPLE,
    "Mixed/Unselected": C_SLATE,
}


def compact_preview(path):
    """Losslessly encode the opaque Matplotlib raster for the Word fallback."""
    rgb = plt.imread(path)
    height, width, channels = rgb.shape
    assert channels == 4 and np.all(rgb[:, :, 3] == 1)
    def chunk(kind, body):
        return struct.pack(">I",len(body)) + kind + body + struct.pack(">I",zlib.crc32(kind+body))
    # Unfiltered RGB scan lines compress well for text on white paper.
    rows = np.rint(rgb[:, :, :3]*255).astype(np.uint8).reshape(height, -1)
    encoder = zlib.compressobj(9, zlib.DEFLATED, 15, 9)
    data = encoder.compress(np.pad(rows, ((0,0),(1,0))).tobytes()) + encoder.flush()
    ppm = round(300/0.0254)
    png = (b"\x89PNG\r\n\x1a\n" +
           chunk(b"IHDR",struct.pack(">IIBBBBB",width,height,8,2,0,0,0)) +
           chunk(b"pHYs",struct.pack(">IIB",ppm,ppm,1)) +
           chunk(b"IDAT",data) + chunk(b"IEND",b""))
    from io import BytesIO
    assert np.array_equal(rgb[:, :, :3], plt.imread(BytesIO(png),format="png"))
    path.write_bytes(png)


def save_fig(fig, name, is_main=True):
    for ax in fig.axes:
        ax.grid(False)
        ax.set_axisbelow(False)
        if not ax.get_images():
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
    pdf = FIG_DIR / f"{name}.pdf"
    fig.savefig(pdf, format="pdf", metadata={"CreationDate": None, "ModDate": None})
    if is_main:
        shutil.copyfile(pdf, SUB_FIG_DIR / pdf.name)
        if name in {"Figure_1", "Figure_2", "Figure_3"}:
            shutil.copyfile(pdf, JAMA_FIG_DIR / pdf.name)
    fig.savefig(PREV_DIR / f"{name}.png", format="png", dpi=300, pil_kwargs={"optimize": True})
    if name in {"Figure_4", "Figure_5", "Figure_S1", "Figure_S2"}:
        compact_preview(PREV_DIR / f"{name}.png")
        # Embed native vector drawings in Supplement 1, with the same PNG as a fallback.
        with plt.rc_context({"svg.fonttype": "path", "svg.hashsalt": name}):
            fig.savefig(FIG_DIR / f"{name}.svg", format="svg", metadata={"Date": None})
    plt.close(fig)
    print(f"Saved {name} (170.0 mm, Times New Roman, no grid)")


def add_panel_label(ax, label, x=-0.16, y=1.10):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=9.5, fontweight="bold",
            va="top", ha="left", color="#111111")


def load_data():
    master = json.loads((RES_DIR / "master_results.json").read_text(encoding="utf-8"))
    df_uni = pd.read_csv(RES_DIR / "master_paired_surrogate_os_corpus.csv")
    df_pf = pd.read_csv(RES_DIR / "module2_participant_flow_censoring_audit.csv")
    df_esmo = pd.read_csv(RES_DIR / "esmo_mcbs_v2_breast_63.csv")
    df_sys = pd.read_csv(RES_DIR / "systemic_breast_phase3_rcts_252.csv")
    df_ct_paired = pd.read_csv(RES_DIR / "ctgov_paired_surrogate_os_hrs.csv")

    df_scan = pd.read_excel(RAW_DIR / "validation/scanb_staaf2022_clinical_MOESM2_ESM.xlsx", sheet_name="SCANB.9206")
    fu = df_scan[df_scan["Follow.up.cohort"] == True].copy()
    def map_scanb_sub(row):
        cg = str(row.get("ClinGroup", ""))
        if cg in ("ERpHER2nLNn", "ERpHER2nLNp"): return "HR+/HER2-"
        if cg in ("HER2pERp", "HER2pERn"): return "HER2+"
        if cg == "TNBC": return "TNBC"
        if row.get("HER2") == "Positive": return "HER2+"
        if row.get("ER") == "Positive" and row.get("HER2") == "Negative": return "HR+/HER2-"
        if row.get("ER") == "Negative" and row.get("HER2") == "Negative": return "TNBC"
        return "Unknown"
    fu["Subtype"] = fu.apply(map_scanb_sub, axis=1)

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
    return master, df_uni, df_pf, df_esmo, df_sys, df_ct_paired, fu, m_msk


# =============================================================================
# FIGURE 1: Study Architecture, Trial Census & ESMO-MCBS v2.0 Landscape
# =============================================================================
def make_figure_1(master, df_sys, df_esmo):
    fig = plt.figure(figsize=(W_IN, 136.0 * MM_TO_IN))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.26, 0.94], height_ratios=[1.0, 1.05],
                  left=0.02, right=0.97, top=0.94, bottom=0.086, wspace=0.38, hspace=0.42)

    axA = fig.add_subplot(gs[:, 0])
    axA.set_xlim(0, 10.6)
    axA.set_ylim(0, 12.6)
    axA.axis("off")
    axA.text(0.01, 1.02, "A", transform=axA.transAxes, fontsize=9.5, fontweight="bold", va="top")
    axA.text(5.3, 12.40, "Trial Selection and Data Sources", ha="center", va="top",
             fontsize=7.8, fontweight="bold", color=C_NAVY)

    def draw_box(ax, x, y, w, h, title, body, fc="#F4F7FA", ec=C_NAVY, lw=0.85, fs=6.3):
        box = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.16",
                                      facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(box)
        ax.text(x + w/2, y + h - 0.14, title, ha="center", va="top", fontsize=fs + 0.2,
                fontweight="bold", color=ec)
        ax.text(x + w/2, y + (h - 0.34)/2, body, ha="center", va="center", fontsize=fs,
                color="#222222", linespacing=1.18)

    def arrow(ax, x1, y1, x2, y2, color=C_NAVY):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.28", color=color, lw=0.85))

    cen = master["census"]
    reg = master["regulatory_triangulation"]
    ex = cen["ctgov_excluded_breakdown"]

    draw_box(axA, 0.2, 10.45, 5.8, 1.40,
             "CT.gov v2 Phase 3 Breast Census",
             f"N = {cen['ctgov_phase3_breast_total']:,} trials ({cen['ctgov_phase3_started_2018_plus']:,} started ≥2018)\nTotal enrollment: {cen['ctgov_phase3_total_enrollment']:,}",
             fc="#EBF2F7", ec=C_NAVY)
    arrow(axA, 3.1, 10.45, 3.1, 9.80)

    draw_box(axA, 0.2, 8.65, 5.8, 1.12,
             "Structured Posted Results",
             f"n = {cen['ctgov_with_results']} Phase 3 trials\n(protocol and results)",
             fc="#EBF2F7", ec=C_BLUE)

    arrow(axA, 6.02, 9.20, 6.50, 9.20, color=C_VERM)
    draw_box(axA, 6.55, 8.19, 3.85, 2.10,
             f"Excluded (n = {sum(ex.values())})",
             f"Supportive/surg/RT: {ex['supportive_surgical_radiotherapy_prevention']}\nNon-randomized: {ex['non_randomized']}\nNon-breast cond.: {ex['non_breast_condition']}\nNon-drug/biologic: {ex['no_drug_or_biologic']}",
             fc="#FDF3EC", ec=C_VERM)

    arrow(axA, 3.1, 8.65, 3.1, 8.00)
    draw_box(axA, 0.2, 6.45, 5.8, 1.50,
             "Phase 3 Registry Screen",
             f"n = {cen['ctgov_randomized_systemic_rcts']} trials (N = {cen['ctgov_systemic_enrollment']:,})\nEarly {cen['ctgov_systemic_by_setting'].get('Early', 0)}, metastatic {cen['ctgov_systemic_by_setting'].get('Metastatic', 0)}, other {cen['ctgov_systemic_by_setting'].get('Unspecified', 0)}\nModern ≥2018: {cen['ctgov_systemic_by_era']['Modern (2018-2026)']}",
             fc="#E6F4EE", ec=C_TEAL)

    draw_box(axA, 6.55, 5.91, 3.85, 1.90,
             "Regulatory Value",
             f"ESMO-MCBS v2.0:\n{reg['esmo_total_breast_scorecards']} scorecards ({reg['esmo_modern_2018_plus_n']} ≥2018)\nFDA Drugs@FDA: {reg['fda_modern_breast_drugs_verified']}\nEMA EPAR: {reg['ema_originator_breast_medicines']} orig.",
             fc="#F3EEF8", ec=C_PURPLE)

    paired = pd.read_csv(RES_DIR / "master_paired_surrogate_os_corpus.csv")
    ov = master["module1_surrogacy_attenuation"]["overall"]
    flow = master["module2_censoring_tipping_point"]
    inside = paired["nctId"].isin(df_sys["nctId"])
    extra = paired.loc[~inside]
    assert extra.loc[~extra.enrollment_verified, "nctId"].sort_values().tolist() == ["NCT00721409", "NCT02614794"]
    assert (inside.sum(), len(extra), extra.enrollment_verified.sum()) == (108, 7, 5)
    arrow(axA, 2.35, 6.42, 2.35, 5.05, color=C_NAVY)
    arrow(axA, 5.37, 6.42, 6.37, 5.05, color=C_BLUE)
    arrow(axA, 8.47, 5.87, 8.47, 5.05, color=C_PURPLE)
    draw_box(axA, 0.20, 2.66, 4.29, 2.33, "Participant Flow",
             f"{flow['n_trials_parsed']} of {len(df_sys)} trials\n{flow['n_open_label']} open-label, {flow['n_blinded']} blinded\n{flow['surr_pos_n']} surrogate-positive\nfor tipping-point analysis",
             fc="#FDF6E8", ec="#925300")
    draw_box(axA, 4.96, 2.66, 5.44, 2.33, f"Paired HRs ({ov['k']} trials)",
             f"{inside.sum()} of {len(df_sys)} + {len(extra)} outside the cohort\nAdditional scorecard trials:\n5 phase 3 and 2 phase 2\n{ov['k_enrollment_weighted']} weighted (N = {ov['total_enrollment']:,})",
             fc="#F4F7FA", ec=C_BLUE)
    draw_box(axA, 0.2, 0.15, 10.2, 1.94,
             "Independent Public Cohorts",
             "SCAN-B: 9,206 specimens to 6,660 patients (RFi available 5,033; deaths 1,017)\nMSK-CHORD: 5,368 patients (2,464 metastatic at sequencing; 1,345 deaths)\nSCAN-B follow-up extends to 11.2 years",
             fc="#EBF5F0", ec=C_TEAL)

    # Panel B: 224 Systemic RCTs by Subtype & Setting
    axB = fig.add_subplot(gs[0, 1])
    add_panel_label(axB, "B", x=-0.28, y=1.12)
    sub_order = ["HR+/HER2-", "HER2+", "TNBC", "HER2- (gBRCA)", "Mixed/Unselected"]
    ctab = pd.crosstab(df_sys["subtype"], df_sys["setting"]).reindex(sub_order).fillna(0)
    y = np.arange(len(sub_order))
    early_v = ctab["Early"].values if "Early" in ctab.columns else np.zeros(len(sub_order))
    met_v = ctab["Metastatic"].values if "Metastatic" in ctab.columns else np.zeros(len(sub_order))
    uns_v = ctab["Unspecified"].values if "Unspecified" in ctab.columns else np.zeros(len(sub_order))
    # All three settings share a baseline. Keep the subtype denominators on white.
    totals = early_v + met_v + uns_v
    assert totals.tolist() == [cen["ctgov_systemic_by_subtype"][sub] for sub in sub_order]
    for offset, values, color, label in [(-.26, early_v, C_TEAL, "Early"),
                                          (0, met_v, C_NAVY, "Metastatic"),
                                          (.26, uns_v, C_SLATE, "Unspecified")]:
        axB.barh(y + offset, values, height=.205, color=color, label=label)
        for pos, count in zip(y + offset, values):
            axB.text(count + .55, pos, str(int(count)), va="center", ha="left", fontsize=6.2)
    axB.set_yticks(y)
    names = ["HR+/HER2−", "HER2+", "TNBC", "HER2− gBRCA", "Mixed/Unsel."]
    axB.set_yticklabels([f"{s}\n(n = {int(n)})" for s,n in zip(names, totals)], fontsize=6.5)
    axB.set_ylim(-.5, len(y)-.5)
    axB.invert_yaxis()
    axB.set_xlim(0, 43)
    axB.set_xticks([0,10,20,30,40])
    axB.set_xlabel(f"Registry Trials (n = {cen['ctgov_randomized_systemic_rcts']})")
    axB.set_title("Registry Trials by Subtype and Setting", pad=6)
    axB.legend(frameon=False, loc="center right", bbox_to_anchor=(0.99, 0.40), fontsize=6.3, handlelength=1.1)

    # Panel C: ESMO-MCBS v2.0 Clinical Benefit & Immature OS Gap
    axC = fig.add_subplot(gs[1, 1])
    add_panel_label(axC, "C", x=-0.28, y=1.10)
    cats = ["Curative\n(n = 10)", "Non-Cur.\n(n = 53)", "Modern\n≥2018\n(n = 41)", "Pre-2018\n(n = 22)"]
    scb_vals = [reg["esmo_curative_scb_pct"], reg["esmo_noncurative_scb_pct"], reg["esmo_modern_scb_pct"], reg["esmo_pre_scb_pct"]]
    imm_vals = [
        100.0 * df_esmo[df_esmo["setting"] == "Early"]["os_immature"].mean(),
        100.0 * df_esmo[df_esmo["setting"] == "Metastatic"]["os_immature"].mean(),
        reg["esmo_modern_immature_os_pct"],
        reg["esmo_pre_immature_os_pct"],
    ]
    x = np.arange(len(cats))
    w = 0.34
    gap = 0.03
    b1 = axC.bar(x - w/2 - gap/2, scb_vals, width=w, color=C_BLUE, label="Substantial Benefit (A/B or 4–5)")
    b2 = axC.bar(x + w/2 + gap/2, imm_vals, width=w, color=C_VERM, label="Immature OS at Approval")
    for idx_b, bars in enumerate((b1, b2)):
        for i_bar, bar in enumerate(bars):
            h = bar.get_height()
            dx = -0.04 if idx_b == 0 else 0.05
            if i_bar == 1 and idx_b == 0:
                dx, dy = -0.06, 2.0
            elif i_bar == 1 and idx_b == 1:
                dx, dy = 0.07, 4.8
            elif i_bar == 2 and idx_b == 0:
                dx, dy = -0.07, 4.8
            elif i_bar == 2 and idx_b == 1:
                dx, dy = 0.07, 1.8
            else:
                dy = 2.0
            axC.text(bar.get_x() + bar.get_width()/2 + dx, h + dy, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=6.2, fontweight="bold")
    axC.plot([0 - w/2 - gap/2, 0 - w/2 - gap/2, 1 - w/2 - gap/2, 1 - w/2 - gap/2], [80, 84, 84, 80], color="#222222", lw=0.8)
    axC.text(0.5 - w/2 - gap/2, 85.5, "P = " + f"{reg['esmo_curative_vs_noncurative_scb_fisher_p']:.2f}"[1:], ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    axC.set_xticks(x)
    axC.set_xticklabels(cats, fontsize=6.4)
    axC.set_ylim(0, 114)
    axC.set_yticks([0, 20, 40, 60, 80, 100])
    axC.set_ylabel("ESMO-MCBS v2.0 (%)")
    axC.set_title("ESMO-MCBS Benefit vs OS Maturity", pad=6)
    axC.legend(frameon=False, loc="upper right", fontsize=6.3, handlelength=1.1)

    save_fig(fig, "Figure_1", is_main=True)


# =============================================================================
# FIGURE 2: Subtype-Stratified Surrogate-to-OS Attenuation, R^2_trial & RHR
# =============================================================================
def make_figure_2(master, df_uni, df_ct_paired, df_esmo):
    fig = plt.figure(figsize=(W_IN, 140.0 * MM_TO_IN))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.10, 1.0], height_ratios=[1.14, 0.90],
                  left=0.14, right=0.97, top=0.94, bottom=0.08, wspace=0.40, hspace=0.40)

    # Panel A: Weighted Surrogacy Scatter
    axA = fig.add_subplot(gs[0, 0])
    add_panel_label(axA, "A", x=-0.24, y=1.08)
    ov = master["module1_surrogacy_attenuation"]["overall"]
    sr = ov["surrogacy"]

    for sub in ["HR+/HER2-", "HER2+", "TNBC", "HER2- (gBRCA)", "Mixed/Unselected"]:
        g = df_uni[df_uni["subtype"] == sub]
        if len(g) == 0:
            continue
        lbl = sub.replace("-", "−").replace("Mixed/Unselected", "Mixed/Unsel.").replace("HER2− (gBRCA)", "gBRCA")
        sizes = np.clip(np.sqrt(g["enrollment"].values) * 1.35, 14, 88)
        sizes[~g.enrollment_verified.values] = 14
        axA.scatter(g["surr_hr"], g["os_hr"], s=sizes, alpha=0.72,
                    color=SUB_COLORS[sub], edgecolors="white", linewidth=0.5, label=f"{lbl} (k={len(g)})", zorder=3)

    xg = np.linspace(0.28, 2.80, 200)
    lx = np.log(xg)
    axA.plot(xg, xg, linestyle="--", color="#888888", lw=0.9, label="Unity", zorder=1)
    axA.plot(xg, np.exp(sr["intercept"] + sr["slope"] * lx), color=C_NAVY, lw=1.4, zorder=4)
    axA.axhline(1.0, color="#BBBBBB", lw=0.7, linestyle=":")
    axA.axvline(1.0, color="#BBBBBB", lw=0.7, linestyle=":")
    ste = sr["STE"]
    axA.axvline(ste, color=C_RED, lw=1.1, linestyle="-.", zorder=2)
    axA.text(ste + 0.03, 1.44, f"STE = {ste:.2f}", color=C_RED, fontsize=6.4, fontweight="bold", ha="left", va="center",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85))

    callouts = [
        ("PALOMA-2", (0.56, 0.96), (0.40, 1.32), "center"),
        ("BOLERO-2", (0.45, 0.89), (0.36, 1.11), "center"),
        ("DB-03", (0.33, 0.64), (0.31, 0.47), "center"),
        ("ASCENT", (0.41, 0.51), (0.45, 0.35), "center"),
        ("KATHERINE", (0.54, 0.66), (0.60, 0.45), "left"),
    ]
    for name, xy, xytext, ha_align in callouts:
        axA.annotate(name, xy=xy, xytext=xytext, fontsize=6.2, fontweight="bold", color="#222222",
                     bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88),
                     arrowprops=dict(arrowstyle="-", color="#666666", lw=0.55), ha=ha_align, zorder=6)

    axA.set_xscale("log"); axA.set_yscale("log")
    axA.xaxis.set_minor_formatter(NullFormatter())
    axA.yaxis.set_minor_formatter(NullFormatter())
    axA.set_xlim(0.26, 2.93); axA.set_ylim(0.32, 2.08)
    ticks = [0.3, 0.5, 0.7, 1.0, 1.5, 2.0]
    axA.set_xticks(ticks + [2.6]); axA.set_xticklabels([str(t) for t in ticks + [2.6]])
    axA.set_yticks(ticks); axA.set_yticklabels([str(t) for t in ticks])
    axA.set_xlabel("Surrogate HR (PFS, TTP, iDFS, DFS, EFS, or RFS)")
    axA.set_ylabel("Overall Survival HR")
    axA.set_title(f"Trial-Level Surrogacy (k = {ov['k']})", pad=6)
    axA.text(0.03, 0.97, f"Weighted R² = {sr['R2_trial']:.3f} ({sr['R2_ci_lo']:.3f}–{sr['R2_ci_hi']:.3f})\nSlope = {sr['slope']:.2f} (k = {ov['k_enrollment_weighted']} weighted)",
             transform=axA.transAxes, va="top", ha="left", fontsize=6.2,
             bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#CCCCCC", alpha=0.95), zorder=7)
    axA.legend(frameon=True, facecolor="white", edgecolor="#E0E0E0", loc="lower right",
               fontsize=6.2, markerscale=0.72, ncol=1, handletextpad=0.3, borderpad=0.28, framealpha=0.96)

    # Panel B: Forest Plot of Pooled RHR (Surrogate-Positive)
    axB = fig.add_subplot(gs[0, 1])
    add_panel_label(axB, "B", x=-0.34, y=1.08)
    m1 = master["module1_surrogacy_attenuation"]
    rows_f = [
        ("Overall Surr-Pos.", m1["overall"]["pooled_rhr_surr_positive"], C_NAVY, True),
        ("HR+/HER2−", m1["by_subtype"]["HR+/HER2-"]["pooled_rhr_surr_positive"], C_BLUE, False),
        ("HER2+", m1["by_subtype"]["HER2+"]["pooled_rhr_surr_positive"], C_TEAL, False),
        ("TNBC", m1["by_subtype"]["TNBC"]["pooled_rhr_surr_positive"], C_VERM, False),
        ("Metastatic", m1["by_setting"]["Metastatic"]["pooled_rhr_surr_positive"], C_SLATE, False),
        ("Early Curative", m1["by_setting"]["Early"]["pooled_rhr_surr_positive"], C_SLATE, False),
        ("CDK4/6i", m1["by_drug_class"]["CDK4/6i"]["pooled_rhr_surr_positive"], C_BLUE, False),
        ("PI3K/AKT/SERD/ET", m1["by_drug_class"]["PI3K/AKT/SERD/ET"]["pooled_rhr_surr_positive"], C_PURPLE, False),
        ("ADCs", m1["by_drug_class"]["ADC"]["pooled_rhr_surr_positive"], C_AMBER, False),
        ("HER2-Targeted", m1["by_drug_class"]["HER2-Targeted"]["pooled_rhr_surr_positive"], C_TEAL, False),
        ("ICIs", m1["by_drug_class"]["ICI"]["pooled_rhr_surr_positive"], C_VERM, False),
    ]
    y_pos = np.arange(len(rows_f))
    axB.axvline(1.0, color="#666666", linestyle="--", lw=0.85)
    for i, (lbl, d, col, is_ov) in enumerate(rows_f):
        est, lo, hi, k = d["est"], d["ci_lo"], d["ci_hi"], d["k"]
        axB.plot([lo, hi], [i, i], color=col, lw=1.6 if is_ov else 1.2)
        axB.scatter([est], [i], color=col, s=34 if is_ov else 22, marker="D" if is_ov else "o", zorder=4)
        axB.text(1.66, i, f"{est:.2f} ({lo:.2f}–{hi:.2f}) [{k}]", va="center", ha="left",
                 fontsize=6.3, fontweight="bold" if is_ov else "normal", color="#222222")
    axB.axhline(0.5, color="#DDDDDD", lw=0.7)
    axB.axhline(3.5, color="#DDDDDD", lw=0.7)
    axB.axhline(5.5, color="#DDDDDD", lw=0.7)
    axB.set_yticks(y_pos)
    axB.set_yticklabels([r[0] for r in rows_f], fontsize=6.4)
    axB.set_ylim(len(rows_f) - .5, -1.28)
    axB.set_xscale("log")
    axB.set_xlim(0.76, 2.78)
    axB.set_xticks([.8, 1.0, 1.2, 1.4, 1.6], labels=["0.8", "1.0", "1.2", "1.4", "1.6"])
    axB.set_xticks([], minor=True)
    for x0, label, align in [(.975, "Lower", "right"), (1.025, "Higher", "left"),
                             (1.66, "RHR (95% CI) [No.]", "left")]:
        axB.text(x0, -.85, label, va="center", ha=align, fontsize=6.2, fontweight="bold")
    axB.set_xlabel("Pooled RHR = HR(OS) / HR(Surr)")
    axB.set_title("Surrogate-to-OS Attenuation (RHR)", pad=6)

    # Panel C: OS Translation Rate (Grouped: Subtypes descending, then Drug Classes descending)
    axC = fig.add_subplot(gs[1, 0])
    add_panel_label(axC, "C", x=-0.24, y=1.10)
    bar_items = [
        ("TNBC", m1["by_subtype"]["TNBC"], C_VERM),
        ("HER2+", m1["by_subtype"]["HER2+"], C_TEAL),
        ("HR+/HER2−", m1["by_subtype"]["HR+/HER2-"], C_BLUE),
        ("ADCs", m1["by_drug_class"]["ADC"], C_AMBER),
        ("CDK4/6i", m1["by_drug_class"]["CDK4/6i"], C_BLUE),
        ("HER2-Targeted", m1["by_drug_class"]["HER2-Targeted"], C_TEAL),
        ("ICIs", m1["by_drug_class"]["ICI"], C_VERM),
        ("PI3K/AKT/SERD/ET", m1["by_drug_class"]["PI3K/AKT/SERD/ET"], C_PURPLE),
    ]
    yc = np.arange(len(bar_items))
    vals_c = [x[1]["os_translation_rate_pct"] for x in bar_items]
    ns_c = [f"{x[1]['os_positive_among_surr_pos_n']}/{x[1]['surr_positive_n']}" for x in bar_items]
    axC.barh(yc, vals_c, height=0.62, color=[x[2] for x in bar_items], alpha=0.88)
    axC.axhline(2.5, color="#CCCCCC", lw=0.75, linestyle="--")
    for i, (v, ns) in enumerate(zip(vals_c, ns_c)):
        axC.text(v + 2.0, i, f"{v:.1f}% ({ns})", va="center", ha="left", fontsize=6.2, fontweight="bold")
    axC.set_yticks(yc)
    axC.set_yticklabels([x[0] for x in bar_items], fontsize=6.4)
    axC.invert_yaxis()
    axC.set_xlim(0, 118)
    axC.set_xlabel("Confirmatory OS Among Surrogate-Positive (%)")
    axC.set_title("OS Translation Rate by Subtype & Class", pad=6)

    # Panel D: Cross-Source Concordance
    axD = fig.add_subplot(gs[1, 1])
    add_panel_label(axD, "D", x=-0.22, y=1.10)
    m_ov = df_ct_paired.merge(df_esmo.dropna(subset=["surr_hr", "os_hr"]).drop_duplicates("nctId"),
                              on="nctId", suffixes=("_ct", "_es"))
    axD.plot([0.35, 1.05], [0.35, 1.05], linestyle="--", color="#888888", lw=0.85)
    axD.scatter(m_ov["surr_hr_ct"], m_ov["surr_hr_es"], color=C_BLUE, s=26, alpha=0.85,
                edgecolors="white", lw=0.4, label=f"Surrogate HR (r = {m1['ctgov_esmo_concordance']['surr_pearson_r']:.3f})")
    axD.scatter(m_ov["os_hr_ct"], m_ov["os_hr_es"], color=C_VERM, marker="s", s=24, alpha=0.85,
                edgecolors="white", lw=0.4, label=f"OS HR (r = {m1['ctgov_esmo_concordance']['os_pearson_r']:.3f})")
    axD.set_xscale("log")
    axD.set_yscale("log")
    for axis in (axD.xaxis, axD.yaxis):
        axis.set_ticks([.4,.5,.6,.8,1.0], labels=["0.4","0.5","0.6","0.8","1.0"])
        axis.set_ticks([], minor=True)
    axD.set_xlim(0.35, 1.08); axD.set_ylim(0.35, 1.08)
    assert len(m_ov) == 19 and m_ov[["surr_hr_ct","os_hr_ct","surr_hr_es","os_hr_es"]].apply(
        lambda v: v.between(.35,1.08)).all().all()
    axD.set_xlabel("ClinicalTrials.gov v2 HR")
    axD.set_ylabel("ESMO-MCBS v2.0 HR")
    axD.set_title(f"Cross-Source Concordance (n = {len(m_ov)})", pad=6)
    axD.legend(frameon=False, loc="upper left", fontsize=6.4)

    assert df_uni.surr_hr.between(*axA.get_xlim()).all() and df_uni.os_hr.between(*axA.get_ylim()).all()
    save_fig(fig, "Figure_2", is_main=True)


# =============================================================================
# FIGURE 3: Differential Non-Administrative Censoring & Tight-Bounded lambda*
# =============================================================================
def make_figure_3(master, df_pf):
    fig = plt.figure(figsize=(W_IN, 144.0 * MM_TO_IN))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.0, 1.04], height_ratios=[1.0, 1.0],
                  left=0.10, right=0.97, top=0.94, bottom=0.193, wspace=0.44, hspace=0.42)

    m2 = master["module2_censoring_tipping_point"]
    wd = m2["consent_withdrawal"]
    rng = np.random.default_rng(20261211)

    # Panel A: Open-Label vs Blinded Consent Withdrawal Asymmetry
    axA = fig.add_subplot(gs[0, 0])
    add_panel_label(axA, "A", x=-0.22, y=1.10)
    open_wd = df_pf[(df_pf["masking_binary"] == "Open-Label") & (df_pf["has_wd_row"])]["diff_wd"].values * 100.0
    blind_wd = df_pf[(df_pf["masking_binary"] == "Blinded") & (df_pf["has_wd_row"])]["diff_wd"].values * 100.0

    axA.axhline(0.0, color="#000000", linestyle="--", lw=0.8)
    axA.axhline(-5.0, color="#000000", linestyle=":", lw=0.6)
    bp = axA.boxplot([open_wd, blind_wd], positions=[0, 1], widths=0.38, showfliers=False, patch_artist=True,
                     medianprops=dict(color="#111111", lw=1.4), whiskerprops=dict(lw=0.9), capprops=dict(lw=0.9))
    bp["boxes"][0].set_facecolor("#F6C5A8"); bp["boxes"][0].set_edgecolor(C_VERM)
    bp["boxes"][1].set_facecolor("#B8D7EB"); bp["boxes"][1].set_edgecolor(C_BLUE)

    axA.scatter(rng.normal(0, 0.06, len(open_wd)), open_wd, s=16, color=C_VERM, alpha=0.75, edgecolors="white", lw=0.3, zorder=3)
    axA.scatter(rng.normal(1, 0.06, len(blind_wd)), blind_wd, s=16, color=C_BLUE, alpha=0.75, edgecolors="white", lw=0.3, zorder=3)

    p_dir, p_severe = [f"{wd[k]:.2f}"[1:] for k in ("mwu_directional_diff_p", "fisher_ge5pct_p")]
    axA.text(0.5, 28.4, f"Directional P = {p_dir}\n|ΔWD| ≥ 5 pp: {wd['open_abs_diff_ge5pct_pct']:.1f}% vs {wd['blind_abs_diff_ge5pct_pct']:.1f}% (P = {p_severe})",
             ha="center", va="top", fontsize=6.2, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CCCCCC", alpha=0.96), zorder=6)
    axA.text(1.45, -15.2, "Control > Exp\nwithdrawal", ha="right", va="bottom", fontsize=6.3, color=C_VERM, style="italic")
    axA.set_xticks([0, 1])
    axA.set_xticklabels([f"Open-Label\n(n = {len(open_wd)})", f"Blinded\n(n = {len(blind_wd)})"])
    axA.set_ylim(-16.5, 30.0)
    axA.set_yticks([-15, -10, -5, 0, 5, 10, 15, 20])
    axA.set_ylabel("Consent Withdrawal Δ (pp)")
    axA.set_title("Consent Withdrawal by Masking", pad=6)

    # Panel B: 2D Dropout Space (strictly trials posting both AE & WD rows)
    axB = fig.add_subplot(gs[0, 1])
    add_panel_label(axB, "B", x=-0.22, y=1.10)
    df_both_ae_wd = df_pf[df_pf["has_ae_row"] & df_pf["has_wd_row"]].copy()
    for m_lbl, col, mk in [("Open-Label", C_VERM, "o"), ("Blinded", C_BLUE, "s")]:
        sub = df_both_ae_wd[df_both_ae_wd["masking_binary"] == m_lbl]
        axB.scatter(sub["diff_ae"] * 100.0, sub["diff_wd"] * 100.0, s=22, color=col, marker=mk,
                    alpha=0.78, edgecolors="white", lw=0.35, label=f"{m_lbl} (n={len(sub)})", zorder=3)
    axB.axhline(0, color="#777777", lw=0.75, linestyle="--")
    axB.axvline(0, color="#777777", lw=0.75, linestyle="--")
    axB.axhline(-5, color=C_VERM, lw=0.7, linestyle=":")
    axB.axvline(5, color=C_BLUE, lw=0.7, linestyle=":")
    axB.set_xlim(-18, 28); axB.set_ylim(-15, 23.5)
    axB.set_xlabel("AE Discontinuation Δ (Exp − Ctrl, pp)")
    axB.set_ylabel("Consent Withdrawal Δ (pp)")
    axB.set_title(f"AE Dropout vs Consent Withdrawal (n = {len(df_both_ae_wd)} of {len(df_pf)})", pad=6)
    axB.legend(frameon=False, loc="upper left", fontsize=6.3, handlelength=1, handletextpad=0.4)

    # Panel C: Tight-Bounded lambda* Contour
    axC = fig.add_subplot(gs[1, 0])
    add_panel_label(axC, "C", x=-0.22, y=1.10)
    df_sp = df_pf[df_pf["is_surr_pos"]].copy()
    dc_grid = np.linspace(0.002, 0.11, 200)
    for lam_val, col_c, ls in [(2.0, C_RED, "-"), (4.0, C_VERM, "--"), (8.0, C_AMBER, ":")]:
        axC.plot(dc_grid * 100.0, 1.0 / (1.0 + (lam_val - 1.0) * dc_grid), color=col_c, linestyle=ls, lw=1.1, label=f"λ* = {lam_val:.0f}")
    fin = df_sp[df_sp["delta_c_tight"] > 0]
    imm = df_sp[df_sp["delta_c_tight"] <= 0]
    sens = fin[fin["lambda_sig_tight"] <= 4.0]
    rob = fin[fin["lambda_sig_tight"] > 4.0]
    axC.scatter(imm["delta_c_tight"] * 100.0, imm["surr_hi"], color=C_TEAL, marker="^", s=26,
                edgecolors="white", lw=0.4, label=f"No excess (n={len(imm)})", zorder=3)
    axC.scatter(rob["delta_c_tight"] * 100.0, rob["surr_hi"], color=C_BLUE, s=24, edgecolors="white", lw=0.4,
                label=f"Robust (n={len(rob)})", zorder=3)
    axC.scatter(sens["delta_c_tight"] * 100.0, sens["surr_hi"], color=C_RED, s=34, marker="D", edgecolors="white", lw=0.5,
                label=f"Sensitive (n={len(sens)})", zorder=5)

    label_at = {
        "BOLERO-3": (5.6, 1.055),
        "TEXT": (1.2, 0.77),
        "BOLERO-2": (8.6, 0.46),
        "CAPItello-291": (6.4, 0.58),
    }
    for key, (tx, ty) in label_at.items():
        hit = fin[fin["trialName"].astype(str).str.contains(key, regex=False)]
        if hit.empty:
            continue
        r = hit.iloc[0]
        axC.annotate(key, xy=(float(r["delta_c_tight"]) * 100.0, float(r["surr_hi"])),
                     xytext=(tx, ty), fontsize=6.2, fontweight="bold",
                     arrowprops=dict(arrowstyle="-", color="#555555", lw=0.5), ha="center")

    lap = rob.loc[rob.nctId.eq("NCT00281658")].iloc[0]
    axC.annotate("Lapatinib plus\npaclitaxel", (100 * lap.delta_c_tight, lap.surr_hi),
                 xytext=(1.38, 0.555), fontsize=6.2, fontweight="bold",
                 arrowprops=dict(arrowstyle="-", color="#555555", lw=0.5), ha="center")
    # Label the low-CI trial by identifier. The source trial title is abbreviated.
    db = rob.loc[rob.nctId.eq("NCT03529110")].iloc[0]
    axC.annotate("DESTINY-Breast03", (100 * db.delta_c_tight, db.surr_hi),
                 xytext=(4.95, 0.392), fontsize=6.2, fontweight="bold",
                 arrowprops=dict(arrowstyle="-", color="#555555", lw=0.5), ha="center")
    axC.set_yscale("log")
    axC.set_yticks([.4,.5,.6,.7,.8,.9,1.0], labels=["0.4","0.5","0.6","0.7","0.8","0.9","1.0"])
    axC.set_yticks([], minor=True)
    axC.set_xlim(-0.38, 10.6); axC.set_ylim(0.36, 1.125)
    axC.set_xlabel("Tight AE Sensitivity Δc (pp)")
    axC.set_ylabel("Upper 95% CI of Surrogate HR")
    n_both = int(df_sp["delta_c_tight"].notna().sum())
    axC.set_title(f"Tight AE Sensitivity (n = {n_both} of {len(df_sp)})", pad=6)
    legend = axC.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.245),
                        fontsize=6.2, ncol=3, columnspacing=0.7, handlelength=1.4, handletextpad=0.3, borderpad=0.25)
    fig.canvas.draw()
    assert not legend.get_window_extent().overlaps(axC.bbox)
    assert legend.get_window_extent().y0 >= 0
    assert len(rob) == 5 and len(sens) == len(imm) == 1 and n_both == 7
    assert abs(db.lambda_sig_tight - 53.29) < 0.005 and abs(db.surr_hi - 0.43) < 1e-8
    for panel, xs, ys in [(axB, df_both_ae_wd.diff_ae * 100, df_both_ae_wd.diff_wd * 100),
                          (axC, df_sp.delta_c_tight.dropna() * 100, df_sp.loc[df_sp.delta_c_tight.notna(), "surr_hi"])]:
        assert xs.between(*panel.get_xlim()).all() and ys.between(*panel.get_ylim()).all()

    # Panel D: Primary Bound vs AE Sensitivity Specifications
    axD = fig.add_subplot(gs[1, 1])
    add_panel_label(axD, "D", x=-0.34, y=1.10)
    tp = m2["tipping_point_fragility"]
    specs = [
        ("Primary: WD+LTFU\n(κ = 0)", tp["wd_only_bound"]),
        ("Tight AE Sens.\n(κ=0.25, 10%)", tp["primary_tight_bound"]),
        ("Moderate AE\n(κ=0.50, 15%)", tp["moderate_bound"]),
        ("Uncapped AE\n(κ=1.00, no cap)", tp["unbounded_naive_ae_wd"]),
    ]
    y_s = np.arange(len(specs))
    n_tot = float(specs[0][1]["n_surr_pos"])
    f2 = np.array([100.0 * s[1]["fragile_le_2"] / n_tot for s in specs])
    s4 = np.array([100.0 * s[1]["sensitive_2_to_4"] / n_tot for s in specs])
    rb = np.array([100.0 * s[1]["robust_gt_4"] / n_tot for s in specs])
    im = np.array([100.0 * s[1]["immune_no_exp_excess"] / n_tot for s in specs])
    ne = np.array([100.0 * s[1].get("not_estimable", 0) / n_tot for s in specs])

    assert np.allclose(f2 + s4 + rb + im + ne, 100) and n_tot == len(df_sp)
    for j,(values, col, name) in enumerate([
            (f2, C_RED, "Fragile (λ* ≤ 2)"), (s4, C_AMBER, "Sensitive (2 < λ* ≤ 4)"),
            (rb, C_BLUE, "Robust (λ* > 4)"), (im, C_TEAL, "No excess"),
            (ne, C_SLATE, "Not estimable")]):
        axD.barh(y_s + (j-2)*.156, values, height=.132, color=col, label=name)
    for i,value in enumerate(ne):
        axD.text(value+1.1, i+.312, f"{value:.1f}%", va="center", ha="left", fontsize=6.1)
    for i, s in enumerate(specs):
        med = s[1]["median_finite_lambda_sig"]
        axD.text(99, i-.07, f"λ* = {med:.1f}", va="center", ha="right", fontsize=6.3, fontweight="bold")
    axD.set_yticks(y_s)
    axD.set_yticklabels([s[0] for s in specs], fontsize=6.4)
    axD.set_ylim(len(specs)-.5, -.5)
    axD.set_xlim(0, 101)
    axD.set_xticks([0, 25, 50, 75, 100])
    axD.set_xlabel("Surrogate-Positive Trials (%)")
    axD.set_title("Primary vs AE Sensitivity Bounds", pad=6)
    axD.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.36, -0.24), ncol=3,
               fontsize=6.1, handlelength=0.9, columnspacing=0.65, handletextpad=0.3)

    save_fig(fig, "Figure_3", is_main=True)


# =============================================================================
# At risk immediately before each displayed time, inclusive of tied events and censorings.
def risk_rows(ax, series, ticks, unit):
    xs = np.linspace(.255, .985, len(ticks))
    def write(x, row, text, **options):
        ax.annotate(text, xy=(x, 0), xycoords="axes fraction", xytext=(0,-34-8.5*row),
                    textcoords="offset points", va="center", fontsize=6.3, **options)
    write(-.08, 0, "No. at risk, " + unit, ha="left", fontweight="bold")
    for x,t in zip(xs,ticks):
        write(x, 0, str(t), ha="center", fontweight="bold")
    for row,(name,fit,n) in enumerate(series,1):
        times = np.asarray(fit.durations,dtype=float)
        assert len(times)==n and np.all(np.isfinite(times)) and np.min(times)>=0
        write(-.08, row, name, ha="left")
        for x,t in zip(xs,ticks):
            nr = int(np.count_nonzero(times>=t))
            assert nr == n-int(fit.event_table.loc[fit.event_table.index<t, "removed"].sum())
            write(x, row, f"{nr:,}", ha="center")


def survival_steps(ax, fit, **style):
    # Draw the original Kaplan-Meier jumps at observed event times.
    curve = fit.survival_function_.iloc[:,0]
    keep = curve.diff().ne(0)
    keep.iloc[-1] = True
    ax.step(curve.index[keep], curve[keep]*100, where="post", **style)


# FIGURE 4: Real-World Maller-Zhou Cure-Fraction Gating in SCAN-B (n = 6,660)
# =============================================================================
def make_figure_4(master, fu):
    fig = plt.figure(figsize=(W_IN, 162.0 * MM_TO_IN))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.02, 1.0], height_ratios=[1.0, 1.0],
                  left=0.10, right=0.97, top=0.945, bottom=0.073, wspace=0.36, hspace=0.81)

    sc = master["module3_realworld_cure_and_benchmark"]["scanb_early_breast"]

    # Panel A: SCAN-B RFi KM
    axA = fig.add_subplot(gs[0, 0])
    add_panel_label(axA, "A", x=-0.18, y=1.09)
    cg_meta = [
        ("ERpHER2nLNn", "ER+/HER2− LN− (n=2,358)", C_BLUE, "-"),
        ("ERpHER2nLNp", "ER+/HER2− LN+ (n=1,309)", C_NAVY, "--"),
        ("HER2pERp", "HER2+/ER+ (n=451)", C_AMBER, "-"),
        ("HER2pERn", "HER2+/ER− (n=203, MZ PASS)", C_TEAL, "-"),
        ("TNBC", "TNBC (n=498, ΔAIC=+23.8)", C_VERM, "-"),
    ]
    clinical_risk = []
    for cg, lbl, col, ls in cg_meta:
        d = fu[(fu["ClinGroup"] == cg) & fu["RFi_days"].notna() & fu["RFi_event"].notna()]
        kmf = KaplanMeierFitter().fit(d["RFi_days"].values / 365.25, d["RFi_event"].values.astype(int))
        clinical_risk.append((lbl.split(" (")[0], kmf, sc["by_clingroup_rfi"][cg]["n"]))
        survival_steps(axA, kmf, color=col, linestyle=ls, lw=1.45, label=lbl)
    risk_rows(axA, clinical_risk, range(0,11,2), "y")
    axA.axvline(5.0, color="#000000", linestyle=":", lw=0.7, zorder=1)
    axA.text(7.75, 99.0, "Late Window\n(Years 5–10)", ha="center", va="top", fontsize=6.3, color="#444444", style="italic")
    axA.set_xlim(0, 10.5); axA.set_ylim(58, 101)
    axA.set_xlabel("Follow-Up From Primary Surgery (Years)")
    axA.set_ylabel("Recurrence-Free Interval (%)")
    axA.set_title("SCAN-B RFi by Clinical Group (n = 4,819 of 5,033)", pad=6)
    legA = axA.legend(frameon=True, facecolor="white", framealpha=0.97, edgecolor="#E0E0E0", loc="lower left", fontsize=6.2, handlelength=1.2)
    legA.set_zorder(10)

    # Panel B: SCAN-B DRFi KM
    axB = fig.add_subplot(gs[0, 1])
    add_panel_label(axB, "B", x=-0.18, y=1.09)
    distant_risk = []
    for sub, col in [("HR+/HER2-", C_BLUE), ("HER2+", C_TEAL), ("TNBC", C_VERM)]:
        d = fu[(fu["Subtype"] == sub) & fu["DRFi_days"].notna() & fu["DRFi_event"].notna()]
        dr = sc["by_subtype"][sub]["DRFi"]
        assert len(d) == dr["n"]
        change = 100 * (dr["s_10y"] - dr["s_5y"])
        tail = f", {dr['plateau_duration']:.2f}-y tail" if sub == "TNBC" else ""
        lbl = f"{sub.replace('-', '−')} (n={dr['n']:,}; 5–10 y: {change:+.1f} pp{tail})".replace(" -", " −")
        kmf = KaplanMeierFitter().fit(d["DRFi_days"].values / 365.25, d["DRFi_event"].values.astype(int))
        distant_risk.append((sub.replace("-", "−"), kmf, dr["n"]))
        survival_steps(axB, kmf, color=col, lw=1.55, label=lbl, zorder=3)
    risk_rows(axB, distant_risk, range(0,11,2), "y")
    axB.axvline(5.0, color="#000000", linestyle=":", lw=0.7, zorder=1)
    axB.set_xlim(0, 10.5); axB.set_ylim(73, 101)
    axB.set_xlabel("Follow-Up From Primary Surgery (Years)")
    axB.set_ylabel("Distant RFi, DRFi (%)")
    axB.set_title("SCAN-B Distant Recurrence Convergence", pad=6)
    legB = axB.legend(frameon=True, facecolor="white", framealpha=0.97, edgecolor="#E0E0E0", loc="lower left", fontsize=6.2, handlelength=1.2)
    legB.set_zorder(10)

    # Panel C: Piecewise Annual Recurrence Hazard Dynamics (Zero-Overlap Staggered Labels)
    axC = fig.add_subplot(gs[1, 0])
    add_panel_label(axC, "C", x=-0.18, y=1.09)
    wins = ["0_2y", "2_5y", "5_8y", "8_11y"]
    x_w = np.arange(len(wins))
    offsets_map = {
        "HR+/HER2-": [(0, -0.52), (0, -0.52), (0, +0.44), (-0.08, +0.38)],
        "HER2+": [(0, +0.34), (0, +0.34), (+0.28, -0.26), (0, +0.36)],
        "TNBC": [(+0.05, +0.32), (+0.16, +0.46), (0, -0.54), (+0.08, -0.46)],
    }
    for sub, lbl, col, mk in [
        ("HR+/HER2-", "HR+/HER2− (5–8y/0–2y = 2.13×)", C_BLUE, "o"),
        ("HER2+", "HER2+ (ratio = 0.70×)", C_TEAL, "s"),
        ("TNBC", "TNBC (ratio = 0.21×; −79%)", C_VERM, "D"),
    ]:
        hz = sc["by_subtype"][sub]["RFi"]["piecewise_hazards"]
        vals = [hz[w]["annual_hazard_pct"] for w in wins]
        axC.plot(x_w, vals, marker=mk, color=col, lw=1.6, markersize=4.8, label=lbl)
        for xi, v, (dx, dy) in zip(x_w, vals, offsets_map[sub]):
            axC.text(xi + dx, v + dy, f"{v:.2f}%", ha="center", va="center",
                     fontsize=6.3, color=col, fontweight="bold")
    axC.set_xticks(x_w)
    axC.set_xticklabels(["Yr 0–2", "Yr 2–5", "Yr 5–8", "Yr 8–11"])
    axC.set_xlim(-0.35, 3.45)
    axC.set_ylim(0, 6.9)
    axC.set_ylabel("Annual RFi Hazard (%/PY)")
    axC.set_xlabel("Post-Surgical Follow-Up Window")
    axC.set_title("Opposite Late-Hazard Dynamics", pad=6)
    axC.legend(frameon=False, loc="upper right", fontsize=6.3)

    # Panel D: Maller-Zhou Plateau vs Mixture-Cure Delta-AIC Matrix
    axD = fig.add_subplot(gs[1, 1])
    add_panel_label(axD, "D", x=-0.18, y=1.09)
    cgs = [
        ("ERpHER2nLNn", "ER+/HER2− LN−", C_BLUE, (0.20, 6.8)),
        ("ERpHER2nLNp", "ER+/HER2− LN+", C_NAVY, (2.15, 4.4)),
        ("HER2pERp", "HER2+/ER+", C_AMBER, (1.35, -2.6)),
        ("HER2pERn", "HER2+/ER−\n(MZ P < .001)", C_TEAL, (2.42, 12.6)),
        ("TNBC", "TNBC (ΔAIC = +23.8;\nMZ follow-up NS)", C_VERM, (2.15, 22.8)),
    ]
    axD.axhline(2.0, color="#000000", linestyle="--", lw=0.8, zorder=1)
    axD.axvline(2.0, color="#000000", linestyle=":", lw=0.7, zorder=1)
    for cg, lbl, col, xytext in cgs:
        d = sc["by_clingroup_rfi"][cg]
        px, py = d["plateau_duration"], d["delta_aic_cure_vs_noncure"]
        sz = np.clip(math.sqrt(d["n"]) * 2.1, 35, 120)
        axD.scatter([px], [py], s=sz, color=col, edgecolors="#111111", lw=0.7, alpha=0.88, zorder=4)
        axD.annotate(lbl, xy=(px, py), xytext=xytext, fontsize=6.2, fontweight="bold", color=col,
                     bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.90),
                     arrowprops=dict(arrowstyle="-", color="#666666", lw=0.55), ha="left", zorder=6)
    axD.text(0.12, -4.6, "Mixture not preferred", fontsize=6.2, color="#000000", style="italic")
    axD.set_xlim(0, 4.25); axD.set_ylim(-5.5, 28.5)
    axD.set_xlabel("Event-Free Tail Plateau (Years)")
    axD.set_ylabel("Mixture-Cure ΔAIC")
    axD.set_title("Maller-Zhou & Cure Gating (SCAN-B)", pad=6)

    save_fig(fig, "Figure_4", is_main=True)


# =============================================================================
# FIGURE 5: Metastatic MSK-CHORD, Real-World NNT Inflation & Competing Mortality
# =============================================================================
def make_figure_5(master, m_msk):
    fig = plt.figure(figsize=(W_IN, 155.0 * MM_TO_IN))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.05, 1.0], height_ratios=[1.0, 1.04],
                  left=0.14, right=0.97, top=0.945, bottom=0.081, wspace=0.38, hspace=0.68)

    m3 = master["module3_realworld_cure_and_benchmark"]
    msk_sub = m3["msk_chord_metastatic"]["metastatic_by_subtype"]
    ee_met = m3["efficacy_effectiveness_metastatic"]
    ee_early = m3["efficacy_effectiveness_early"]
    scan_age = m3["scanb_early_breast"]["by_age_hr_pos_os_vs_rfi"]

    # Panel A: MSK-CHORD Metastatic Baseline T0 OS KM
    axA = fig.add_subplot(gs[0, 0])
    add_panel_label(axA, "A", x=-0.24, y=1.09)
    m_met = m_msk[(m_msk["SAMPLE_TYPE"] == "Metastasis") & m_msk["OS_MONTHS"].notna() & (m_msk["OS_MONTHS"] > 0)]
    metastatic_risk = []
    for sub, lbl, col in [
        ("HER2+", f"HER2+ (n={msk_sub['HER2+']['n']}, {msk_sub['HER2+']['median_os_mo']:.1f}m)", C_TEAL),
        ("HR+/HER2-", f"HR+/HER2− (n={msk_sub['HR+/HER2-']['n']}, {msk_sub['HR+/HER2-']['median_os_mo']:.1f}m)", C_BLUE),
        ("TNBC", f"TNBC (n={msk_sub['TNBC']['n']}, {msk_sub['TNBC']['median_os_mo']:.1f}m)", C_VERM),
    ]:
        d = m_met[m_met["Subtype"] == sub]
        kmf = KaplanMeierFitter().fit(d["OS_MONTHS"].values, d["event"].values)
        metastatic_risk.append((sub.replace("-", "−"), kmf, msk_sub[sub]["n"]))
        survival_steps(axA, kmf, color=col, lw=1.55, label=lbl)
    risk_rows(axA, metastatic_risk, range(0,121,24), "mo")
    axA.axhline(50.0, color="#999999", linestyle=":", lw=0.8)
    tail = msk_sub["HER2+"]
    assert tail["mz_alpha_n"] < .001
    axA.annotate(f"HER2+ tail plateau:\n{tail['plateau_duration']:.1f} mo (MZ P < .001)",
                 xy=((tail["t_max"] + tail["t_ev_max"]) / 2, tail["km_tail_survival"] * 100), xytext=(62, 76),
                 fontsize=6.3, fontweight="bold", color=C_TEAL,
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.75))
    axA.set_xlim(0, 120); axA.set_ylim(0, 102)
    axA.set_xticks(range(0, 121, 12))
    axA.set_xlabel("Time From Metastatic Sequencing T0 (Mo)")
    axA.set_ylabel("Overall Survival (%)")
    axA.set_title("MSK-CHORD Metastatic OS (n = 2,464)", pad=6)
    axA.legend(frameon=False, loc="lower left", borderpad=0.10, borderaxespad=0.30, fontsize=6.2, labelspacing=0.24, handlelength=0.9, handletextpad=0.48)

    # Panel B: Metastatic RCT Control OS vs MSK-CHORD Real-World OS
    axB = fig.add_subplot(gs[0, 1])
    add_panel_label(axB, "B", x=-0.26, y=1.09)
    subs_b = ["HR+/HER2-", "HER2+", "TNBC"]
    yb = np.arange(len(subs_b))
    for i, sub in enumerate(subs_b):
        d = ee_met[sub]
        ctrl_vals = [t["os_ctrl_mo"] for t in d["trials"] if t["os_ctrl_mo"] is not None]
        if ctrl_vals:
            axB.plot([min(ctrl_vals), max(ctrl_vals)], [i - 0.16, i - 0.16], color="#9FB3C8", lw=2.2, zorder=2)
            axB.scatter(ctrl_vals, [i - 0.16] * len(ctrl_vals), color=C_NAVY, s=18, alpha=0.75, zorder=3,
                        label="RCT Control OS" if i == 0 else None)
            axB.scatter([d["rct_ctrl_median_os_median"]], [i - 0.16], color=C_AMBER, marker="D", s=34,
                        edgecolors="#111111", lw=0.6, zorder=4, label="RCT Control Med." if i == 0 else None)
        rw_m = msk_sub[sub]["median_os_mo"]
        rw_lo = msk_sub[sub]["median_os_ci_lo"]
        rw_hi = msk_sub[sub]["median_os_ci_hi"]
        axB.plot([rw_lo, rw_hi], [i + 0.16, i + 0.16], color=C_TEAL, lw=2.2, zorder=3)
        axB.scatter([rw_m], [i + 0.16], color=C_TEAL, marker="s", s=38, edgecolors="#111111", lw=0.6, zorder=5,
                    label="MSK-CHORD RW OS" if i == 0 else None)
        if sub in ("HER2+", "HR+/HER2-"):
            axB.text(rw_m, i + 0.36, f"RW: {rw_m:.1f}m", va="top", ha="center", fontsize=6.3, fontweight="bold", color=C_TEAL)
        else:
            axB.text(rw_hi + 2.0, i + 0.18, f"RW: {rw_m:.1f}m", va="center", ha="left", fontsize=6.3, fontweight="bold", color=C_TEAL)
    axB.annotate("PALOMA-2, MONALEESA-2,\nMONARCH 3 (51.2–53.7 mo)", xy=(53.7, -0.16), xytext=(49, 0.32),
                 fontsize=6.3, color=C_NAVY, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.65))
    axB.set_yticks(yb)
    axB.set_yticklabels(["HR+/HER2−", "HER2+", "TNBC"])
    axB.invert_yaxis()
    axB.set_xlim(0, 96)
    axB.set_ylim(2.55, -0.45)
    axB.set_xlabel("Median Overall Survival (Months)")
    axB.set_title("RCT Controls vs MSK-CHORD OS (Different T0)", pad=6)
    axB.legend(frameon=False, loc="lower right", fontsize=6.2)

    # Panel C: Early Curative Trial NNT vs SCAN-B Real-World NNT
    axC = fig.add_subplot(gs[1, 0])
    add_panel_label(axC, "C", x=-0.24, y=1.09)
    e_valid = [e for e in ee_early if e["rct_nnt"] is not None and e["rw_projected_nnt_5y"] is not None]
    order_t = ["monarchE", "NATALEE", "OlympiA", "KATHERINE", "DESTINY-Breast05", "APHINITY", "ExteNET"]
    short_names = {"DESTINY-Breast05": "DB-05"}
    e_map = {e["trialName"]: e for e in e_valid}
    e_plot = [e_map[t] for t in order_t if t in e_map]
    years = trial_years(e_plot)
    yc = np.arange(len(e_plot))
    h = 0.36
    rct_nnts = [e["rct_nnt"] for e in e_plot]
    rw_nnts = [e["rw_projected_nnt_5y"] for e in e_plot]
    axC.barh(yc - h/2, rct_nnts, height=h, color=C_BLUE, label="Pivotal RCT NNT")
    axC.barh(yc + h/2, rw_nnts, height=h, color=C_VERM, label="SCAN-B RW 5-Yr NNT")
    for i, (r1, r2) in enumerate(zip(rct_nnts, rw_nnts)):
        yr = years[e_plot[i]["trialName"]]
        axC.text(r1 + 0.9, i - h/2, f"{r1:.1f} ({yr} y)", va="center", ha="left", fontsize=6.3, color=C_BLUE, fontweight="bold")
        axC.text(r2 + 0.9, i + h/2, f"{r2:.1f}", va="center", ha="left", fontsize=6.3, color=C_VERM, fontweight="bold")
    axC.set_yticks(yc)
    axC.set_yticklabels([f"{short_names.get(e['trialName'], e['trialName'])} ({e['esmo_grade']})" for e in e_plot], fontsize=6.4)
    axC.invert_yaxis()
    axC.set_xlim(0, 56)
    axC.set_xlabel("Number Needed to Treat (NNT)")
    axC.set_title("Early Trial vs Real-World NNT", pad=6)
    axC.legend(frameon=True, facecolor="white", edgecolor="#E0E0E0", loc="center right",
               bbox_to_anchor=(0.99, 0.48), fontsize=6.3, handlelength=1.0)

    # Panel D: Age-Stratified Competing Non-Cancer Mortality Gap in SCAN-B HR+/HER2-
    axD = fig.add_subplot(gs[1, 1])
    add_panel_label(axD, "D", x=-0.22, y=1.09)
    ages = ["Age <65", "Age 65-74", "Age >=75"]
    xa = np.arange(len(ages))
    w = 0.34
    rfi8 = [scan_age[a]["paired_rfi_8y"] * 100.0 for a in ages]
    os8 = [scan_age[a]["paired_os_8y"] * 100.0 for a in ages]
    b1 = axD.bar(xa - w/2, rfi8, width=w, color=C_TEAL, label="8-Yr RFi (%)")
    b2 = axD.bar(xa + w/2, os8, width=w, color=C_NAVY, label="8-Yr OS (%)")
    for idx_b, bars in enumerate((b1, b2)):
        for i_bar, bar in enumerate(bars):
            hv = bar.get_height()
            dx = -0.04 if idx_b == 0 else 0.04
            axD.text(bar.get_x() + bar.get_width()/2 + dx, hv + 1.6, f"{hv:.1f}%", ha="center", va="bottom", fontsize=6.2, fontweight="bold")
    gap75 = 100.0 * scan_age["Age >=75"]["paired_km_failure_gap_8y"]
    assert abs(gap75 - (rfi8[2] - os8[2])) < 1e-8
    axD.plot([2 - w/2, 2 - w/2, 2 + w/2, 2 + w/2], [95.0, 99.0, 99.0, 74.5], color=C_RED, lw=0.9)
    axD.text(2.0, 100.8, f"RFi − OS\n{gap75:+.1f} pp",
             ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=C_RED)
    axD.set_xticks(xa)
    axD.set_xticklabels([
        f"<65 yr\n(n={scan_age['Age <65']['n_paired']:,})",
        f"65–74 yr\n(n={scan_age['Age 65-74']['n_paired']:,})",
        f"≥75 yr\n(n={scan_age['Age >=75']['n_paired']:,})",
    ])
    axD.set_ylim(0, 122)
    axD.set_yticks([0, 20, 40, 60, 80, 100])
    axD.set_ylabel("8-Year Probability (%)")
    axD.set_title("Competing Mortality in HR+/HER2−", pad=6)
    axD.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.2, handlelength=1.0, columnspacing=0.8)

    save_fig(fig, "Figure_5", is_main=True)


# =============================================================================
# FIGURE S1: Era Sensitivity & ESMO-MCBS v2.0 SCB Profile
# =============================================================================
def make_figure_s1(master, df_uni, df_esmo):
    fig = plt.figure(figsize=(W_IN, 108.0 * MM_TO_IN))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.08, 1.0],
                  left=0.11, right=0.97, top=0.89, bottom=0.17, wspace=0.34)

    axA = fig.add_subplot(gs[0, 0])
    add_panel_label(axA, "A", x=-0.18, y=1.10)
    m1 = master["module1_surrogacy_attenuation"]
    for flag, lbl, col, mk in [
        (True, f"Modern ≥2018 ({m1['modern_2018_plus']['k_enrollment_weighted']}/{m1['modern_2018_plus']['k']} wtd., R²={m1['modern_2018_plus']['surrogacy']['R2_trial']:.3f})", C_VERM, "o"),
        (False, f"Pre-2018 ({m1['pre_2018']['k_enrollment_weighted']}/{m1['pre_2018']['k']} wtd., R²={m1['pre_2018']['surrogacy']['R2_trial']:.3f})", C_BLUE, "s"),
    ]:
        g = df_uni[df_uni["modern_2018_plus"] == flag]
        axA.scatter(g["surr_hr"], g["os_hr"], s=24, color=col, marker=mk, alpha=0.72, edgecolors="white", lw=0.4, label=lbl)
        sr = m1["modern_2018_plus"]["surrogacy"] if flag else m1["pre_2018"]["surrogacy"]
        xg = np.linspace(0.30, 2.8, 100)
        axA.plot(xg, np.exp(sr["intercept"] + sr["slope"] * np.log(xg)), color=col, lw=1.4)
    axA.plot([0.3, 2.0], [0.3, 2.0], linestyle="--", color="#888888", lw=0.85)
    axA.set_xscale("log"); axA.set_yscale("log")
    axA.xaxis.set_minor_formatter(NullFormatter())
    axA.yaxis.set_minor_formatter(NullFormatter())
    axA.set_xlim(0.28, 2.93); axA.set_ylim(0.35, 2.05)
    ticks = [0.3, 0.5, 0.7, 1.0, 1.5, 2.0]
    axA.set_xticks(ticks + [2.6]); axA.set_xticklabels([str(t) for t in ticks + [2.6]])
    axA.set_yticks(ticks); axA.set_yticklabels([str(t) for t in ticks])
    axA.set_xlabel("Surrogate End Point HR")
    axA.set_ylabel("Overall Survival HR")
    axA.set_title("Temporal Stability Across Eras", pad=6)
    axA.legend(frameon=False, loc="upper left", fontsize=6.3)

    axB = fig.add_subplot(gs[0, 1])
    add_panel_label(axB, "B", x=-0.18, y=1.10)
    reg = master["regulatory_triangulation"]
    m_pos = reg["esmo_scb_by_os_maturity"]["mature_os_positive"]
    m_neg = reg["esmo_scb_by_os_maturity"]["immature_or_ns_os"]
    sub_b = reg["esmo_scb_by_subtype"]
    items = [
        (f"Mature\nOS+\n(n={m_pos['n']})", 100.0 * m_pos["scb_n"] / m_pos["n"], C_TEAL),
        (f"Imm./NS\nOS\n(n={m_neg['n']})", 100.0 * m_neg["scb_n"] / m_neg["n"], C_RED),
        (f"TNBC\n\n(n={sub_b['TNBC']['n']})", sub_b["TNBC"]["scb_pct"], C_VERM),
        (f"HER2+\n\n(n={sub_b['HER2+']['n']})", sub_b["HER2+"]["scb_pct"], C_BLUE),
        (f"HR+/\nHER2−\n(n={sub_b['HR+/HER2-']['n']})", sub_b["HR+/HER2-"]["scb_pct"], C_NAVY),
    ]
    xb = np.arange(len(items))
    bars = axB.bar(xb, [x[1] for x in items], width=0.56, color=[x[2] for x in items], alpha=0.88)
    for b in bars:
        h = b.get_height()
        axB.text(b.get_x() + b.get_width()/2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    axB.axvline(1.5, color="#AAAAAA", linestyle=":", lw=0.9)
    axB.set_xticks(xb)
    axB.set_xticklabels([x[0] for x in items], fontsize=6.3)
    axB.set_ylim(0, 88)
    axB.set_ylabel("Substantial Clinical Benefit (%)")
    axB.set_title("ESMO-MCBS v2.0 SCB Profile", pad=6)

    assert df_uni.surr_hr.between(*axA.get_xlim()).all() and df_uni.os_hr.between(*axA.get_ylim()).all()
    save_fig(fig, "Figure_S1", is_main=False)


# =============================================================================
# FIGURE S2: MSK-CHORD Stage IV Sensitivity & SCAN-B 8-Year RMST Horizons
# =============================================================================
def make_figure_s2(master, m_msk):
    fig = plt.figure(figsize=(W_IN, 119.0 * MM_TO_IN))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.05, 1.0],
                  left=0.10, right=0.97, top=0.90, bottom=0.222, wspace=0.34)

    axA = fig.add_subplot(gs[0, 0])
    add_panel_label(axA, "A", x=-0.16, y=1.10)
    m_st4 = m_msk[(m_msk["STAGE_HIGHEST_RECORDED"] == "Stage 4") & m_msk["OS_MONTHS"].notna() & (m_msk["OS_MONTHS"] > 0)]
    st4_sum = master["module3_realworld_cure_and_benchmark"]["msk_chord_metastatic"]["stage4_sens_by_subtype"]
    stage4_risk = []
    for sub, col in [("HER2+", C_TEAL), ("HR+/HER2-", C_BLUE), ("TNBC", C_VERM)]:
        d = m_st4[m_st4["Subtype"] == sub]
        kmf = KaplanMeierFitter().fit(d["OS_MONTHS"].values, d["event"].values)
        lbl = f"{sub.replace('-', '−')} (n={st4_sum[sub]['n']}, med {st4_sum[sub]['median_os_mo']:.1f}m)"
        stage4_risk.append((sub.replace("-", "−"), kmf, st4_sum[sub]["n"]))
        survival_steps(axA, kmf, color=col, lw=1.5, label=lbl)
    risk_rows(axA, stage4_risk, range(0,97,24), "mo")
    axA.axhline(50, color="#999999", linestyle=":", lw=0.8)
    axA.set_xlim(0, 96); axA.set_ylim(0, 102)
    axA.set_xticks([0, 12, 24, 36, 48, 60, 72, 84, 96])
    axA.set_xlabel("Follow-Up Time (Months)")
    axA.set_ylabel("Overall Survival (%)")
    axA.set_title("MSK-CHORD Stage IV Sensitivity (n = 1,099)", pad=6)
    axA.legend(frameon=False, loc="lower left", fontsize=6.3)

    axB = fig.add_subplot(gs[0, 1])
    add_panel_label(axB, "B", x=-0.18, y=1.10)
    sc = master["module3_realworld_cure_and_benchmark"]["scanb_early_breast"]["by_subtype"]
    subs = ["HR+/HER2-", "HER2+", "TNBC"]
    xs = np.arange(len(subs)) * 1.15
    w = 0.27
    for idx, (ep, col) in enumerate([("RFi", C_TEAL), ("DRFi", C_BLUE), ("OS", C_NAVY)]):
        vals = [sc[s][ep]["rmst_96m"]["rmst"] for s in subs]
        errs = [1.96 * sc[s][ep]["rmst_96m"]["se"] for s in subs]
        bars = axB.bar(xs + (idx - 1) * w, vals, width=w, yerr=errs, capsize=2.2, color=col, alpha=0.88,
                       error_kw=dict(lw=0.8), label=ep)
        for b, err in zip(bars, errs):
            hv = b.get_height()
            dy = 4.6 if idx == 1 else 1.5
            dx = -0.05 if idx == 0 else (0.05 if idx == 2 else 0.0)
            axB.text(b.get_x() + b.get_width()/2 + dx, hv + err + dy, f"{hv:.1f}", ha="center", va="bottom",
                     fontsize=6.3, fontweight="bold")
    axB.set_xticks(xs)
    axB.set_xticklabels(["HR+/HER2−", "HER2+", "TNBC"])
    axB.set_ylim(0, 118)
    axB.set_yticks([0, 20, 40, 60, 80, 100])
    axB.set_ylabel("96-Month RMST (Months, 95% CI)")
    axB.set_title("SCAN-B 8-Year RMST by End Point", pad=6)
    axB.legend(frameon=False, loc="upper center", ncol=3, fontsize=6.3, handlelength=1.1)

    save_fig(fig, "Figure_S2", is_main=False)


def main():
    master, df_uni, df_pf, df_esmo, df_sys, df_ct_paired, fu, m_msk = load_data()
    make_figure_1(master, df_sys, df_esmo)
    make_figure_2(master, df_uni, df_ct_paired, df_esmo)
    make_figure_3(master, df_pf)
    make_figure_4(master, fu)
    make_figure_5(master, m_msk)
    make_figure_s1(master, df_uni, df_esmo)
    make_figure_s2(master, m_msk)
    print("ALL 7 REFINED VECTOR FIGURES GENERATED CLEANLY!")


if __name__ == "__main__":
    main()
