#!/usr/bin/env python3
"""build_report_assets.py

Aggregate Step 11 CSV artifacts across up to 4 models (RoBERTa Base, RoBERTa-FT,
DistilBERT Base, DistilBERT-FT) and generate publication-ready Typst tables and
vector PDF figures for the Results section.

Report scope (per updated spec):
  - Table 1 : Setup, task baseline & encoding robustness (NO SAE_CONFIG column)
  - Table 2 : Core comparison — Encoding vs. TCAV vs. Steering vs. Erasure
              (12 compact rows: 4 models x 3 concepts; full per-layer CSV saved
              alongside as table2_full_by_layer.csv)
  - Table 3 : Intentionally omitted (minimal pairs excluded to save space)
  - Fig 1   : Hero cross-model heatmap (Encoding AUC | Pareto Steering | Erasure)
  - Fig 2   : Dose-response curves (signed alpha vs. flip_lift, with peak KL;
              supports --fig2-mode kl for KL vs. flip_lift)
  - Fig 3   : Cross-model erasure dumbbell comparison (c=1 vs c=0 across ALL
              target layers, incl. DistilBERT L05, with null +/- 1 std bands)
  - Audit   : audit_checks.md verifying known pipeline bugs & discrepancies

Known pipeline guards enforced automatically:
  1. Drops `table6.summary_label` on load (hardcoded "rank-1 parity vs rand" bug)
     and recomputes `z_vs_null` and `c1_over_c0` from raw numeric columns.
  2. Filters `raw_dose_response` and `table5b` by `(method, role)` tuple because
     `matched_latent_ctrl` is stored in `role` under `method == "sae_latent_add"`.
  3. Never maps integer `class_idx` to class names (label order differs across
     checkpoints, e.g., DistilBERT Base vs. DistilBERT-FT); always uses `class`.
  4. Keeps `table5a` strictly for Pareto held-out numbers and `table5b` /
     `raw_dose_response` strictly for dose-response, auditing `rnd_flip` drift.
  5. Verifies `table1_concept_prevalence` total count (expected 102,193 vs. 121k
     draft estimate) and logs `qual2` off-target `high_kl_flip_max` counts.

Usage examples:
  python build_report_assets.py --artifacts-root ./Artifacts --out-dir ./report_assets
  python build_report_assets.py --model-dir "RoBERTa Base=./Artifacts/RoBERTa" ^
      --model-dir "RoBERTa-FT=./Artifacts/RoBERTa-FT" ^
      --model-dir "DistilBERT Base=./Artifacts/DistilBERT" ^
      --model-dir "DistilBERT-FT=./Artifacts/DistilBERT-FT"
  python build_report_assets.py --fig2-depth mid --fig2-concept has_negation --fig2-mode alpha
  python build_report_assets.py --hero-erasure sae_latent_zero --save-png
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Constants & Styling (matched to report.typ: A4, 1in margins -> 159.2 mm wide)
# ---------------------------------------------------------------------------

PRINT_WIDTH_IN = 6.27  # 210 mm - 2 * 25.4 mm

CONCEPT_ORDER = ["has_negation", "has_strong_polarity", "has_contrast"]
CONCEPT_SHORT = {
    "has_negation": "Negation",
    "has_strong_polarity": "Strong pol.",
    "has_contrast": "Contrast",
}
CONCEPT_COMPACT = {
    "has_negation": "neg.",
    "has_strong_polarity": "str. pol.",
    "has_contrast": "contr.",
}

DEFAULT_MODEL_SPECS: List[Tuple[str, str, List[str]]] = [
    (
        "RoBERTa Base",
        "RB",
        [
            "RoBERTa",
            "RoBERTa-Base",
            "RoBERTa_Base",
            "roberta_base",
            "roberta-base",
            "roberta",
        ],
    ),
    (
        "RoBERTa-FT",
        "RFT",
        [
            "RoBERTa-FT",
            "RoBERTa_FT",
            "roberta_ft",
            "roberta-ft",
            "RoBERTa-Finetuned",
            "RoBERTa_Finetuned",
            "roberta_dynasent_ft_5070",
        ],
    ),
    (
        "DistilBERT Base",
        "DB",
        [
            "DistilBERT",
            "DistilBERT-Base",
            "DistilBERT_Base",
            "distilbert_base",
            "distilbert-base",
            "distilbert",
        ],
    ),
    (
        "DistilBERT-FT",
        "DFT",
        [
            "DistilBERT-FT",
            "DistilBERT_FT",
            "distilbert_ft",
            "distilbert-ft",
            "DistilBERT-Finetuned",
            "DistilBERT_Finetuned",
            "distilbert_dynasent_ft_5070",
        ],
    ),
]

SHORT_BY_DISPLAY = {d: s for d, s, _ in DEFAULT_MODEL_SPECS}

REQUIRED_CSVS = [
    "table1_baseline.csv",
    "table1_target_layers.csv",
    "table2a_cav_selectivity_length.csv",
    "table2b_lexical_controls_by_class.csv",
    "raw_tcav.csv",
    "table5a_pareto_heldout_steering.csv",
    "table5b_dose_response_summary.csv",
    "raw_dose_response.csv",
    "table6_encoding_leverage_erasure.csv",
]

OPTIONAL_CSVS = [
    "table1_concept_prevalence.csv",
    "table4a_sae_diagnostics.csv",
    "table4b_sae_alignment_clamping.csv",
    "raw_layer_probing.csv",
    "raw_sae_causal.csv",
    "qual2_steering_stratified_examples.csv",
]

SUBDIR_SEARCH_ORDER = ["tables", "raw", "qualitative", ""]

# Colorblind-safe Okabe-Ito-inspired muted academic palette
PALETTE = {
    "cav": "#1F5F99",       # deep blue
    "sae_dec": "#C8521A",   # burnt orange / vermilion
    "sae_lat": "#1A8A68",   # muted teal-green
    "ctrl": "#6B7280",      # neutral slate gray
    "grid": "#E5E7EB",
    "spine": "#4B5563",
    "text": "#111827",
    "muted": "#6B7280",
    "band": "#CBD5E1",
}

SERIES_META = [
    ("cav_add", "CAV add", PALETTE["cav"], "o", "-", 1.65),
    ("sae_dec_add", "SAE dec. add", PALETTE["sae_dec"], "s", "-", 1.65),
    ("sae_latent_add", "SAE latent add", PALETTE["sae_lat"], "^", "--", 1.5),
    ("matched_latent_ctrl", "Matched ctrl", PALETTE["ctrl"], "D", ":", 1.35),
]

ERASURE_META = [
    ("CAV", "CAV rank-1", PALETTE["cav"], +0.26),
    ("SAE_latent_zero", "SAE latent zero", PALETTE["sae_lat"], 0.00),
    ("SAE_wdec_rank1", "SAE W_dec rank-1", PALETTE["sae_dec"], -0.26),
]


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial", "Helvetica"],
            "font.size": 7.5,
            "axes.titlesize": 8.3,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.5,
            "axes.edgecolor": PALETTE["spine"],
            "axes.linewidth": 0.65,
            "axes.labelcolor": PALETTE["text"],
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "xtick.color": PALETTE["text"],
            "ytick.color": PALETTE["text"],
            "legend.fontsize": 6.8,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#D1D5DB",
            "legend.framealpha": 0.95,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": True,
        }
    )


# ---------------------------------------------------------------------------
# Data Loading & Normalization Helpers
# ---------------------------------------------------------------------------

@dataclass
class ModelBundle:
    name: str
    short: str
    path: Path
    dfs: Dict[str, pd.DataFrame]
    layers_sorted: List[str]
    depth_map: Dict[str, str]   # {"Early": "L02", "Mid": "L04", "Final": "L06"}
    rel_depth: Dict[str, float] # {"L02": 0.3333, ...}
    n_layers_total: int


def _safe_stdout_utf8() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _layer_num(layer_str: str) -> int:
    m = re.search(r"(\d+)", str(layer_str))
    return int(m.group(1)) if m else 999


def _canon_series_key(df: pd.DataFrame) -> pd.Series:
    """Resolve (method, role) into canonical steering series key."""
    method = df["method"].astype(str).str.strip()
    role = df["role"].astype(str).str.strip() if "role" in df.columns else pd.Series("concept", index=df.index)
    out = method.copy()
    mask_ctrl = (method == "sae_latent_add") & (role == "matched_latent_ctrl")
    out.loc[mask_ctrl] = "matched_latent_ctrl"
    # Defensive fallback if an export ever places matched_latent_ctrl in method
    out.loc[method == "matched_latent_ctrl"] = "matched_latent_ctrl"
    return out


def _as_bool_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False)
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "t"])


def _find_csv(model_dir: Path, filename: str) -> Optional[Path]:
    for sub in SUBDIR_SEARCH_ORDER:
        candidate = (model_dir / sub / filename) if sub else (model_dir / filename)
        if candidate.is_file():
            return candidate
    matches = sorted(
        p for p in model_dir.rglob(filename)
        if p.is_file() and not any(part.startswith(".") for part in p.parts)
    )
    if matches:
        return matches[0]
    return None


def _auto_discover_models(artifacts_root: Path) -> List[Tuple[str, str, Path]]:
    if not artifacts_root.is_dir():
        return []
    subdirs = {d.name.lower(): d for d in artifacts_root.iterdir() if d.is_dir()}
    found: List[Tuple[str, str, Path]] = []
    used_paths = set()

    for display_name, short_code, aliases in DEFAULT_MODEL_SPECS:
        matched_path: Optional[Path] = None
        for alias in aliases:
            cand = subdirs.get(alias.lower())
            if cand is not None and cand not in used_paths:
                if _find_csv(cand, "table1_baseline.csv") is not None:
                    matched_path = cand
                    break
        if matched_path is None:
            # Soft substring fallback while avoiding base matching "-ft"
            for low_name, dpath in sorted(subdirs.items()):
                if dpath in used_paths:
                    continue
                if _find_csv(dpath, "table1_baseline.csv") is None:
                    continue
                is_ft_dir = any(tok in low_name for tok in ["ft", "finetun", "fine-tun", "fine_tun"])
                want_ft = "ft" in short_code.lower()
                arch = "roberta" if "roberta" in display_name.lower() else "distilbert"
                if arch in low_name and is_ft_dir == want_ft:
                    matched_path = dpath
                    break
        if matched_path is not None:
            found.append((display_name, short_code, matched_path))
            used_paths.add(matched_path)
    return found


def _parse_model_dir_overrides(overrides: Sequence[str]) -> List[Tuple[str, str, Path]]:
    parsed: List[Tuple[str, str, Path]] = []
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid --model-dir '{item}'. Expected format: 'Display Name=./path/to/dir'")
        label, path_str = item.split("=", 1)
        label = label.strip()
        p = Path(path_str.strip())
        short = SHORT_BY_DISPLAY.get(label)
        if short is None:
            # Build compact short code
            parts = re.findall(r"[A-Za-z0-9]+", label)
            short = "".join(w[:2].upper() if len(w) > 1 else w.upper() for w in parts[:3])[:4] or "MOD"
        parsed.append((label, short, p))
    return parsed


def _build_depth_map(layers_sorted: List[str], rel_depth: Dict[str, float]) -> Dict[str, str]:
    """Map Early / Mid / Final cleanly to target layers.

    - 3 target layers (e.g. RoBERTa L03, L07, L12): Early, Mid, Final directly.
    - 4 target layers (e.g. DistilBERT L02, L04, L05, L06): L02->Early,
      L04->Mid (closest to 0.5-0.67), L06->Final. L05 is retained in full CSV
      exports and Figure 3.
    """
    if not layers_sorted:
        return {}
    if len(layers_sorted) == 3:
        return {"Early": layers_sorted[0], "Mid": layers_sorted[1], "Final": layers_sorted[2]}
    early = layers_sorted[0]
    final = layers_sorted[-1]
    middle_candidates = layers_sorted[1:-1]
    if not middle_candidates:
        return {"Early": early, "Mid": early, "Final": final}
    # Choose middle layer closest to 0.60 relative depth (aligns L04=0.67 with L07=0.58)
    mid = min(middle_candidates, key=lambda lyr: abs(rel_depth.get(lyr, 0.5) - 0.60))
    return {"Early": early, "Mid": mid, "Final": final}


def load_model_bundle(
    name: str,
    short: str,
    model_dir: Path,
    audit_lines: List[str],
) -> ModelBundle:
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found for '{name}': {model_dir}")

    dfs: Dict[str, pd.DataFrame] = {}
    missing_req: List[str] = []
    for fn in REQUIRED_CSVS:
        fp = _find_csv(model_dir, fn)
        if fp is None:
            missing_req.append(fn)
        else:
            dfs[fn] = pd.read_csv(fp)
    if missing_req:
        raise FileNotFoundError(
            f"Model '{name}' ({model_dir}) is missing required CSVs: {', '.join(missing_req)}"
        )

    found_opt: List[str] = []
    for fn in OPTIONAL_CSVS:
        fp = _find_csv(model_dir, fn)
        if fp is not None:
            dfs[fn] = pd.read_csv(fp)
            found_opt.append(fn)

    # Guard #1: Drop table6.summary_label immediately & recompute z / selectivity
    t6 = dfs["table6_encoding_leverage_erasure.csv"].copy()
    if "summary_label" in t6.columns:
        hardcoded_vals = t6.loc[t6["source"] == "SAE_wdec_rank1", "summary_label"].dropna().unique().tolist()
        t6 = t6.drop(columns=["summary_label"])
        audit_lines.append(
            f"- **{name}** `table6.summary_label` dropped on load "
            f"(observed `SAE_wdec_rank1` labels: `{hardcoded_vals}`); `z_vs_null` and `c1/c0` recomputed numerically."
        )
    t6["z_vs_null"] = np.where(
        t6["null_flip_std"] > 0,
        t6["flip_lift_vs_null"] / t6["null_flip_std"],
        np.where(t6["flip_lift_vs_null"] > 0, np.inf, np.where(t6["flip_lift_vs_null"] < 0, -np.inf, 0.0)),
    )
    t6["c1_over_c0"] = np.where(
        t6["ablation_flip_c0"] > 0,
        t6["ablation_flip_c1"] / t6["ablation_flip_c0"],
        np.where(t6["ablation_flip_c1"] > 0, np.inf, np.nan),
    )
    dfs["table6_encoding_leverage_erasure.csv"] = t6

    # Guard #2: Canonical (method, role) key for dose-response tables
    for key in ["table5b_dose_response_summary.csv", "raw_dose_response.csv"]:
        d = dfs[key].copy()
        d["series_key"] = _canon_series_key(d)
        dfs[key] = d

    # Guard #3: Verify raw_tcav FDR bool
    tcav = dfs["raw_tcav.csv"].copy()
    if "p_value_fdr" in tcav.columns:
        tcav["is_sig_fdr"] = pd.to_numeric(tcav["p_value_fdr"], errors="coerce") < 0.05
    elif "sig_fdr_0.05" in tcav.columns:
        tcav["is_sig_fdr"] = _as_bool_series(tcav["sig_fdr_0.05"])
    else:
        raise KeyError(f"{name}: raw_tcav.csv lacks both 'p_value_fdr' and 'sig_fdr_0.05'.")
    dfs["raw_tcav.csv"] = tcav

    # Layer ordering & relative depth metadata
    tl = dfs["table1_target_layers.csv"].copy()
    tl["layer"] = tl["layer"].astype(str).str.strip()
    tl = tl.sort_values(by="layer", key=lambda s: s.map(_layer_num))
    layers_sorted = tl["layer"].tolist()
    n_layers_total = int(tl["n_layers_total"].iloc[0]) if "n_layers_total" in tl.columns else max(_layer_num(l) for l in layers_sorted)
    rel_depth: Dict[str, float] = {}
    for _, row in tl.iterrows():
        if "rel_depth" in tl.columns and pd.notna(row["rel_depth"]):
            rel_depth[row["layer"]] = float(row["rel_depth"])
        else:
            rel_depth[row["layer"]] = _layer_num(row["layer"]) / max(n_layers_total, 1)
    depth_map = _build_depth_map(layers_sorted, rel_depth)

    audit_lines.append(
        f"- **{name}** (`{short}`): loaded `{len(REQUIRED_CSVS)}` required + `{len(found_opt)}` optional CSVs "
        f"from `{model_dir}`; layers `{layers_sorted}` (aligned E/M/F: `{depth_map}`)."
    )

    return ModelBundle(
        name=name,
        short=short,
        path=model_dir,
        dfs=dfs,
        layers_sorted=layers_sorted,
        depth_map=depth_map,
        rel_depth=rel_depth,
        n_layers_total=n_layers_total,
    )


# ---------------------------------------------------------------------------
# Audit Checks (saved to audit_checks.md)
# ---------------------------------------------------------------------------

def run_audit_checks(bundles: List[ModelBundle], load_log: List[str], out_dir: Path) -> None:
    lines: List[str] = [
        "# Cross-Model Asset Build — Audit Checks",
        "",
        "## 1. Loaded Artifacts & Bug Guards",
        *load_log,
        "",
        "## 2. Dataset Size Verification (`table1_concept_prevalence.csv`)",
    ]
    for b in bundles:
        if "table1_concept_prevalence.csv" in b.dfs:
            cp = b.dfs["table1_concept_prevalence.csv"]
            needed = ["train_all", "val_all", "test_all"]
            sub = cp[cp["split"].isin(needed)]
            if len(sub) == 3:
                total = int(sub["n_samples"].sum())
                status = "OK (matches 102,193)" if total == 102193 else f"CHECK (expected 102,193, got {total:,})"
                detail = ", ".join(f"{r['split']}={int(r['n_samples']):,}" for _, r in sub.iterrows())
                lines.append(f"- **{b.name}**: `{total:,}` total ({detail}) — **{status}**")
            else:
                lines.append(f"- **{b.name}**: splits found `{cp['split'].tolist()}` (could not sum train/val/test_all)")
        else:
            lines.append(f"- **{b.name}**: `table1_concept_prevalence.csv` not present (skipped).")

    lines.extend(["", "## 3. `class_idx` Mapping Check (`raw_tcav.csv`)"])
    maps_seen: Dict[str, str] = {}
    for b in bundles:
        tcav = b.dfs["raw_tcav.csv"]
        if {"class", "class_idx"}.issubset(tcav.columns):
            mp = tcav[["class_idx", "class"]].drop_duplicates().sort_values("class_idx")
            desc = ", ".join(f"{int(r['class_idx'])}={r['class']}" for _, r in mp.iterrows())
            maps_seen[b.name] = desc
            lines.append(f"- **{b.name}**: `{desc}`")
        else:
            lines.append(f"- **{b.name}**: `class_idx` column absent (grouped by `class` string only).")
    if len(set(maps_seen.values())) > 1:
        lines.append(
            "- **Warning (handled safely)**: `class_idx` integer encoding differs across models. "
            "`build_report_assets.py` never indexes by `class_idx`."
        )

    lines.extend(["", "## 4. `table5a` vs `raw_dose_response` Consistency Check"])
    for b in bundles:
        t5a = b.dfs["table5a_pareto_heldout_steering.csv"]
        dr = b.dfs["raw_dose_response.csv"]
        dr_cav = dr[dr["series_key"] == "cav_add"].copy()
        merged = t5a.merge(
            dr_cav[["layer", "concept", "alpha", "flip_rate", "rnd_flip", "kl_div"]],
            left_on=["layer", "concept", "chosen_alpha"],
            right_on=["layer", "concept", "alpha"],
            how="left",
            suffixes=("_t5a", "_dr"),
        )
        if merged["rnd_flip"].notna().any():
            d_flip = (merged["test_flip_rate"] - merged["flip_rate"]).abs().max()
            d_kl = (merged["test_kl_div"] - merged["kl_div"]).abs().max()
            d_rnd = (merged["test_rnd_flip"] - merged["rnd_flip"]).abs().max()
            lines.append(
                f"- **{b.name}**: max `|Δtest_flip_rate|` = `{d_flip:.5f}`, "
                f"max `|Δkl_div|` = `{d_kl:.5f}`, max `|Δrnd_flip|` = `{d_rnd:.5f}` "
                f"(table5a kept strictly separate from dose-response)."
            )
        else:
            lines.append(f"- **{b.name}**: no overlapping `(layer, concept, alpha)` rows matched.")

    lines.extend(["", "## 5. Pareto Steering & Qualitative Off-Target Summary"])
    for b in bundles:
        t5a = b.dfs["table5a_pareto_heldout_steering.csv"]
        n_tot = len(t5a)
        n_fb = int((t5a["selection_status"] == "non_positive_delta_fallback").sum())
        n_pos = int((t5a["test_flip_lift"] > 0).sum())
        n_2s = int((t5a["test_flip_lift"] > 2.0 * t5a["test_rnd_flip_std"]).sum())
        n_a4 = int((t5a["chosen_alpha"].abs() >= 4.0).sum())
        line = (
            f"- **{b.name}**: Pareto ok `{n_tot - n_fb}/{n_tot}` (fallback `{n_fb}`), "
            f"`lift>0`: `{n_pos}/{n_tot}`, `>2σ`: `{n_2s}/{n_tot}`, `|α|=4`: `{n_a4}/{n_tot}`"
        )
        if "qual2_steering_stratified_examples.csv" in b.dfs:
            q2 = b.dfs["qual2_steering_stratified_examples.csv"]
            hq = q2[q2["case_type"] == "high_kl_flip_max"]
            if len(hq) > 0 and "has_concept" in hq.columns:
                n_off = int((hq["has_concept"] == 0).sum())
                line += f"; `qual2 high_kl_flip_max` off-target (`has_concept=0`): **`{n_off}/{len(hq)}`**"
        lines.append(line)

    lines.extend(["", "## 6. SAE Diagnostics Snapshot (excluded from Table 1 by design)"])
    for b in bundles:
        if "table4a_sae_diagnostics.csv" in b.dfs:
            t4a = b.dfs["table4a_sae_diagnostics.csv"]
            parts = []
            for _, r in t4a.sort_values("layer", key=lambda s: s.map(_layer_num)).iterrows():
                l0_pct = 100.0 * float(r["l0_mean"]) / float(r["d_hidden"]) if float(r["d_hidden"]) > 0 else np.nan
                parts.append(
                    f"{r['layer']}: NMSE={r['nmse']:.4f}, L0={l0_pct:.2f}%, "
                    f"dead={100*r['dead_latent_frac']:.2f}%, ep={int(r['best_epoch'])}/{int(r['stop_epoch'])}, "
                    f"KL={r['kl_div_vs_base']:.5f}, agree={r['pred_agreement']:.4f}"
                )
            lines.append(f"- **{b.name}**: " + " | ".join(parts))
        else:
            lines.append(f"- **{b.name}**: `table4a_sae_diagnostics.csv` not present.")

    lines.extend(["", "## 7. Notable Erasure Anomalies (`table6`, recomputed numerically)"])
    for b in bundles:
        t6 = b.dfs["table6_encoding_leverage_erasure.csv"]
        wdec = t6[t6["source"] == "SAE_wdec_rank1"].sort_values("flip_lift_vs_null", ascending=False)
        if not wdec.empty:
            top = wdec.iloc[0]
            lines.append(
                f"- **{b.name}** max `SAE_wdec_rank1`: `{top['layer']} {top['concept']}` "
                f"(id `{int(top['id'])}`): lift=`{top['flip_lift_vs_null']:+.4f}`, "
                f"z=`{top['z_vs_null']:+.2f}`, c1=`{top['ablation_flip_c1']:.4f}`, "
                f"c0=`{top['ablation_flip_c0']:.4f}`, Δacc=`{top['delta_acc_vs_base']:+.4f}`."
            )
        lat_anom = t6[
            (t6["source"] == "SAE_latent_zero")
            & (t6["flip_lift_vs_null"] >= 0.01)
            & ((t6["ablation_flip_c1"] == 0) | (t6["c1_over_c0"] < 2.0))
        ]
        for _, r in lat_anom.iterrows():
            lines.append(
                f"- **{b.name}** low-specificity `SAE_latent_zero`: `{r['layer']} {r['concept']}` "
                f"(id `{int(r['id'])}`): lift=`{r['flip_lift_vs_null']:+.4f}`, "
                f"c1=`{r['ablation_flip_c1']:.4f}`, c0=`{r['ablation_flip_c0']:.4f}`."
            )

    (out_dir / "audit_checks.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Formatting & Typst / Markdown Export Helpers
# ---------------------------------------------------------------------------

def _fmt_ratio(val: float) -> str:
    if pd.isna(val):
        return "—"
    if np.isinf(val):
        return "∞"
    if val >= 100:
        return f"{val:.0f}×"
    return f"{val:.1f}×"


def _fmt_signed(val: float, dec: int = 3) -> str:
    if pd.isna(val):
        return "—"
    return f"{val:+.{dec}f}"


def _fmt_float(val: float, dec: int = 3) -> str:
    if pd.isna(val):
        return "—"
    return f"{val:.{dec}f}"


def _escape_typst(text: str) -> str:
    """Escape Typst markup characters inside content blocks (preserving newlines -> backslash breaks)."""
    s = str(text)
    s = s.replace("\\", "\\\\")
    s = s.replace("#", "\\#")
    s = s.replace("$", "\\$")
    s = s.replace("_", "\\_")
    s = s.replace("*", "\\*")
    s = s.replace("@", "\\@")
    s = s.replace("<", "\\<")
    s = s.replace(">", "\\>")
    # Preserve literal line breaks cleanly inside Typst cells
    s = s.replace("\n", " #linebreak() ")
    return s


def _df_to_markdown(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = [str(row[c]).replace("\n", " / ").replace("|", "\\|") for c in headers]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _write_typst_table(
    path: Path,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths: Sequence[str],
    aligns: Sequence[str],
    caption: str,
    label: str,
    footnote: str = "",
    font_size: str = "7pt",
    group_every: Optional[int] = None,
) -> None:
    lines: List[str] = [
        "// Auto-generated by build_report_assets.py — do not edit manually",
        "#figure(",
        "  [",
        f"    #set text(size: {font_size})",
        "    #table(",
        f"      columns: ({', '.join(col_widths)}),",
        f"      align: ({', '.join(aligns)}),",
        "      inset: (x: 3.5pt, y: 3.2pt),",
        "      stroke: none,",
        "      table.hline(y: 0, stroke: 0.9pt),",
        "      table.header(",
    ]
    for h in headers:
        lines.append(f"        [*{_escape_typst(h)}*],")
    lines.append("      ),")
    lines.append("      table.hline(y: 1, stroke: 0.55pt),")

    for i, r in enumerate(rows):
        if group_every and i > 0 and i % group_every == 0:
            lines.append(f"      table.hline(y: {i + 1}, stroke: (thickness: 0.35pt, paint: luma(170))),")
        for cell in r:
            lines.append(f"      [{_escape_typst(cell)}],")

    lines.append("      table.hline(stroke: 0.9pt),")
    lines.append("    )")
    if footnote:
        lines.extend(
            [
                "    #v(2pt)",
                f"    #align(left)[#text(size: 6.4pt, fill: luma(80))[{_escape_typst(footnote)}]]",
            ]
        )
    lines.extend(
        [
            "  ],",
            f"  caption: [{_escape_typst(caption)}],",
            f") <{label}>",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Table 1 — Setup, Task Baseline & Encoding Robustness (NO SAE_CONFIG column)
# ---------------------------------------------------------------------------

def build_table1(bundles: List[ModelBundle], tables_dir: Path) -> pd.DataFrame:
    raw_rows: List[Dict[str, object]] = []
    typ_rows: List[List[str]] = []

    for b in bundles:
        t1b = b.dfs["table1_baseline.csv"]
        def _split_vals(sp: str) -> Tuple[float, float, int]:
            r = t1b[t1b["split"] == sp]
            if r.empty:
                return np.nan, np.nan, 0
            return float(r["accuracy"].iloc[0]), float(r["macro_f1"].iloc[0]), int(r["n_samples"].iloc[0])

        acc_all, f1_all, n_all = _split_vals("test_overall")
        acc_r1, f1_r1, n_r1 = _split_vals("test_R1")
        acc_r2, f1_r2, n_r2 = _split_vals("test_R2")
        delta_r1_r2 = acc_r1 - acc_r2 if (pd.notna(acc_r1) and pd.notna(acc_r2)) else np.nan

        t2a = b.dfs["table2a_cav_selectivity_length.csv"].copy()
        auc_mean, auc_min, auc_max = float(t2a["roc_auc"].mean()), float(t2a["roc_auc"].min()), float(t2a["roc_auc"].max())
        cos_mean, cos_min, cos_max = float(t2a["cav_cos"].mean()), float(t2a["cav_cos"].min()), float(t2a["cav_cos"].max())
        if {"std_auc", "lm_auc"}.issubset(t2a.columns):
            max_d_auc = float((t2a["std_auc"] - t2a["lm_auc"]).abs().max())
        else:
            max_d_auc = np.nan

        t2b = b.dfs["table2b_lexical_controls_by_class.csv"].copy()
        n_t2b = len(t2b)
        n_lex_sig = int((pd.to_numeric(t2b["p_val_paired_lex"], errors="coerce") < 0.05).sum())
        n_lm_sig = int((pd.to_numeric(t2b["p_val_paired_lm"], errors="coerce") < 0.05).sum())
        lex_auc_min, lex_auc_max = float(t2b["lex_ctrl_auc"].min()), float(t2b["lex_ctrl_auc"].max())

        layers_str = ", ".join(f"{l} ({b.rel_depth[l]:.2f})" for l in b.layers_sorted)
        layers_compact = ", ".join(
            f"{l} ({b.rel_depth[l]:.2f})"
            for l in b.layers_sorted[:2]
        ) + (
            "\n" + ", ".join(f"{l} ({b.rel_depth[l]:.2f})" for l in b.layers_sorted[2:])
            if len(b.layers_sorted) > 2 else ""
        )

        raw_rows.append(
            {
                "model": b.name,
                "short": b.short,
                "n_layers": b.n_layers_total,
                "target_layers": layers_str,
                "n_test_overall": n_all,
                "acc_overall": round(acc_all, 4),
                "f1_overall": round(f1_all, 4),
                "acc_R1": round(acc_r1, 4),
                "f1_R1": round(f1_r1, 4),
                "acc_R2": round(acc_r2, 4),
                "f1_R2": round(f1_r2, 4),
                "delta_R1_minus_R2_acc": round(delta_r1_r2, 4),
                "cav_auc_mean": round(auc_mean, 4),
                "cav_auc_min": round(auc_min, 4),
                "cav_auc_max": round(auc_max, 4),
                "cav_cos_mean": round(cos_mean, 4),
                "cav_cos_min": round(cos_min, 4),
                "cav_cos_max": round(cos_max, 4),
                "lm_max_abs_delta_auc": round(max_d_auc, 4),
                "lex_ctrl_sig_paired": f"{n_lex_sig}/{n_t2b}",
                "lm_tcav_sig_paired": f"{n_lm_sig}/{n_t2b}",
                "lex_ctrl_auc_min": round(lex_auc_min, 4),
                "lex_ctrl_auc_max": round(lex_auc_max, 4),
            }
        )

        typ_rows.append(
            [
                f"{b.name}\n({b.n_layers_total}L, {b.short})",
                layers_compact,
                f"{acc_all:.3f} / {f1_all:.3f}",
                f"{acc_r1:.3f} / {acc_r2:.3f}\n(Δ {delta_r1_r2:+.3f})",
                f"{auc_mean:.3f}\n[{auc_min:.3f}–{auc_max:.3f}]",
                f"{cos_mean:.3f} [{cos_min:.2f}–{cos_max:.2f}]\nmax|ΔAUC| {max_d_auc:.3f}",
                f"lex {n_lex_sig}/{n_t2b}\n(AUC {lex_auc_min:.2f}–{lex_auc_max:.2f})",
            ]
        )

    df = pd.DataFrame(raw_rows)
    df.to_csv(tables_dir / "table1_setup_encoding.csv", index=False, encoding="utf-8")

    md_df = pd.DataFrame(
        typ_rows,
        columns=[
            "Model",
            "Target Layers (l/L)",
            "Acc / F1 (All)",
            "Acc R1 / R2 (Δ)",
            "CAV AUC (mean [min–max])",
            "LM cav_cos / max|ΔAUC|",
            "Lex. ctrl (paired p<0.05)",
        ],
    )
    (tables_dir / "table1_setup_encoding.md").write_text(
        "# Table 1 — Setup, Task Baseline & Encoding Robustness\n\n" + _df_to_markdown(md_df),
        encoding="utf-8",
    )

    _write_typst_table(
        path=tables_dir / "table1_setup_encoding.typ",
        headers=[
            "Model",
            "Target layers (l/L)",
            "Acc / F1\n(overall)",
            "Acc R1 / R2\n(Δ R1−R2)",
            "CAV ROC-AUC\nmean [min–max]",
            "Length-match\ncav_cos / |ΔAUC|",
            "Neutral filler\nctrl (p < 0.05)",
        ],
        rows=typ_rows,
        col_widths=["1.15fr", "1.45fr", "0.95fr", "1.00fr", "1.02fr", "1.22fr", "1.05fr"],
        aligns=["left", "left", "center", "center", "center", "center", "center"],
        caption=(
            "Setup, DynaSent test performance (n = 4,320; R1 n = 3,600, R2 n = 720), "
            "and linear concept-encoding robustness across target layers and the three concepts "
            "(has_negation, has_contrast, has_strong_polarity)."
        ),
        label="tab:setup-encoding",
        footnote=(
            "LM = length-matched control (std vs. lm, n = 600); |ΔAUC| = max |std_auc − lm_auc|. "
            "Neutral filler = concept-free lexical control (n = 404); fraction denotes (layer, concept, class) rows "
            "with paired t-test p < 0.05 vs. real TCAV scores. Note: DistilBERT Base shows reversed R1 < R2 accuracy."
        ),
        font_size="6.8pt",
    )
    return df


# ---------------------------------------------------------------------------
# Table 2 — Core Comparison: Encoding vs. TCAV vs. Steering vs. Erasure
# ---------------------------------------------------------------------------

def build_table2(bundles: List[ModelBundle], tables_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    full_rows: List[Dict[str, object]] = []
    compact_csv_rows: List[Dict[str, object]] = []
    typ_rows: List[List[str]] = []

    for b in bundles:
        t2a = b.dfs["table2a_cav_selectivity_length.csv"]
        tcav = b.dfs["raw_tcav.csv"]
        t5a = b.dfs["table5a_pareto_heldout_steering.csv"]
        t5b = b.dfs["table5b_dose_response_summary.csv"]
        t6 = b.dfs["table6_encoding_leverage_erasure.csv"]
        t4b = b.dfs.get("table4b_sae_alignment_clamping.csv")

        # --- Full per-(model, layer, concept) audit CSV (preserves L05 & W_dec) ---
        for layer in b.layers_sorted:
            for concept in CONCEPT_ORDER:
                r2a = t2a[(t2a["layer"] == layer) & (t2a["concept"] == concept)]
                rt = tcav[(tcav["layer"] == layer) & (tcav["concept"] == concept)]
                r5a = t5a[(t5a["layer"] == layer) & (t5a["concept"] == concept)]
                r5b = t5b[(t5b["layer"] == layer) & (t5b["concept"] == concept)]
                r6 = t6[(t6["layer"] == layer) & (t6["concept"] == concept)]

                rec: Dict[str, object] = {
                    "model": b.name,
                    "short": b.short,
                    "layer": layer,
                    "rel_depth": round(b.rel_depth.get(layer, np.nan), 4),
                    "concept": concept,
                    "cav_auc": round(float(r2a["roc_auc"].iloc[0]), 4) if not r2a.empty else np.nan,
                    "cav_cos_lm": round(float(r2a["cav_cos"].iloc[0]), 4) if not r2a.empty else np.nan,
                    "tcav_sig_fdr": int(rt["is_sig_fdr"].sum()),
                    "tcav_total": len(rt),
                }

                if not r5a.empty:
                    best_p = r5a.loc[r5a["test_flip_lift"].idxmax()]
                    rec["pareto_best_alpha"] = float(best_p["chosen_alpha"])
                    rec["pareto_best_status"] = str(best_p["selection_status"])
                    rec["pareto_best_flip_lift"] = round(float(best_p["test_flip_lift"]), 4)
                    rec["pareto_best_rnd_std"] = round(float(best_p["test_rnd_flip_std"]), 4)
                    rec["pareto_best_kl"] = round(float(best_p["test_kl_div"]), 4)
                    rec["pareto_gt_2sigma"] = bool(best_p["test_flip_lift"] > 2.0 * best_p["test_rnd_flip_std"])

                for sk, prefix in [
                    ("cav_add", "dr_cav"),
                    ("sae_dec_add", "dr_dec"),
                    ("sae_latent_add", "dr_lat"),
                    ("matched_latent_ctrl", "dr_ctrl"),
                ]:
                    rs = r5b[r5b["series_key"] == sk]
                    if not rs.empty:
                        rr = rs.iloc[0]
                        rec[f"{prefix}_max_lift"] = round(float(rr["max_flip_lift"]), 4)
                        rec[f"{prefix}_alpha"] = float(rr["alpha_at_max_flip_lift"])
                        rec[f"{prefix}_kl"] = round(float(rr["kl_at_max_flip_lift"]), 4)
                        rec[f"{prefix}_spearman"] = round(float(rr["spearman_abs_alpha_flip_lift"]), 3)

                for src, prefix in [
                    ("CAV", "er_cav"),
                    ("SAE_latent_zero", "er_lat"),
                    ("SAE_wdec_rank1", "er_wdec"),
                ]:
                    re_ = r6[r6["source"] == src]
                    if not re_.empty:
                        rr = re_.iloc[0]
                        rec[f"{prefix}_lift"] = round(float(rr["flip_lift_vs_null"]), 4)
                        rec[f"{prefix}_z"] = round(float(rr["z_vs_null"]), 2) if np.isfinite(rr["z_vs_null"]) else str(rr["z_vs_null"])
                        rec[f"{prefix}_c1"] = round(float(rr["ablation_flip_c1"]), 4)
                        rec[f"{prefix}_c0"] = round(float(rr["ablation_flip_c0"]), 4)
                        rec[f"{prefix}_c1_over_c0"] = round(float(rr["c1_over_c0"]), 2) if np.isfinite(rr["c1_over_c0"]) else ("inf" if np.isinf(rr["c1_over_c0"]) else np.nan)
                        rec[f"{prefix}_d_acc"] = round(float(rr["delta_acc_vs_base"]), 4)

                if t4b is not None:
                    r4b = t4b[(t4b["layer"] == layer) & (t4b["concept"] == concept)]
                    if not r4b.empty:
                        rec["sae_best_latent_id"] = int(r4b["best_latent_id"].iloc[0])
                        rec["sae_cos_to_cav"] = round(float(r4b["cos_to_cav"].iloc[0]), 4)
                        rec["sae_firing_freq"] = round(float(r4b["firing_freq"].iloc[0]), 4)

                full_rows.append(rec)

        # --- Compact 12-row Table 2: (model, concept) peak across target layers ---
        for concept in CONCEPT_ORDER:
            sub_2a = t2a[t2a["concept"] == concept]
            sub_tcav = tcav[tcav["concept"] == concept]
            sub_5a = t5a[t5a["concept"] == concept]
            sub_5b = t5b[t5b["concept"] == concept]
            sub_6 = t6[t6["concept"] == concept]

            auc_min, auc_max = float(sub_2a["roc_auc"].min()), float(sub_2a["roc_auc"].max())
            tcav_sig, tcav_tot = int(sub_tcav["is_sig_fdr"].sum()), len(sub_tcav)

            # Best held-out Pareto steering row
            bp = sub_5a.loc[sub_5a["test_flip_lift"].idxmax()]
            bp_lift = float(bp["test_flip_lift"])
            bp_std = float(bp["test_rnd_flip_std"])
            bp_2s = bp_lift > 2.0 * bp_std
            bp_all_fb = bool((sub_5a["selection_status"] == "non_positive_delta_fallback").all())
            bp_alpha = float(bp["chosen_alpha"])
            bp_layer = str(bp["layer"])
            bp_flag = "*" if bp_2s else ("†" if bp_all_fb else "")
            pareto_cell = f"{bp_lift:+.3f}{bp_flag}\n({bp_layer}, {bp_alpha:+.1f})"

            # Peak Dose-Response (CAV | SAE_dec) across layers
            dr_cav_sub = sub_5b[sub_5b["series_key"] == "cav_add"]
            dr_dec_sub = sub_5b[sub_5b["series_key"] == "sae_dec_add"]
            dr_lat_sub = sub_5b[sub_5b["series_key"] == "sae_latent_add"]
            bcav = dr_cav_sub.loc[dr_cav_sub["max_flip_lift"].idxmax()]
            bdec = dr_dec_sub.loc[dr_dec_sub["max_flip_lift"].idxmax()]
            blat = dr_lat_sub.loc[dr_lat_sub["max_flip_lift"].idxmax()]
            dr_cell = (
                f"C {bcav['max_flip_lift']:+.3f} ({bcav['layer']})\n"
                f"D {bdec['max_flip_lift']:+.3f} ({bdec['layer']})"
            )

            # Peak Erasure (CAV and SAE_latent_zero) across layers
            def _erasure_cell(src: str) -> Tuple[str, Dict[str, object]]:
                esub = sub_6[sub_6["source"] == src]
                be = esub.loc[esub["flip_lift_vs_null"].idxmax()]
                lift = float(be["flip_lift_vs_null"])
                z = float(be["z_vs_null"])
                c1 = float(be["ablation_flip_c1"])
                c0 = float(be["ablation_flip_c0"])
                ratio = float(be["c1_over_c0"]) if pd.notna(be["c1_over_c0"]) else np.nan
                lyr = str(be["layer"])
                flags = ""
                if (np.isfinite(z) and z > 2.0) or (np.isinf(z) and lift > 0):
                    flags += "*"
                if c1 == 0.0 and lift >= 0.01:
                    flags += "○"
                elif pd.notna(ratio) and ratio < 2.0 and lift >= 0.05:
                    flags += "‡"
                text = f"{lift:+.3f}{flags} ({lyr})\n{_fmt_ratio(ratio)}"
                meta = {"lift": lift, "layer": lyr, "z": z, "c1": c1, "c0": c0, "ratio": ratio}
                return text, meta

            er_cav_cell, er_cav_meta = _erasure_cell("CAV")
            er_lat_cell, er_lat_meta = _erasure_cell("SAE_latent_zero")

            compact_csv_rows.append(
                {
                    "model": b.name,
                    "short": b.short,
                    "concept": concept,
                    "cav_auc_min": round(auc_min, 4),
                    "cav_auc_max": round(auc_max, 4),
                    "tcav_sig_fdr": f"{tcav_sig}/{tcav_tot}",
                    "pareto_best_lift": round(bp_lift, 4),
                    "pareto_best_layer": bp_layer,
                    "pareto_best_alpha": bp_alpha,
                    "pareto_gt_2sigma": bp_2s,
                    "dr_cav_peak_lift": round(float(bcav["max_flip_lift"]), 4),
                    "dr_cav_peak_layer": str(bcav["layer"]),
                    "dr_cav_peak_rho": round(float(bcav["spearman_abs_alpha_flip_lift"]), 3),
                    "dr_dec_peak_lift": round(float(bdec["max_flip_lift"]), 4),
                    "dr_dec_peak_layer": str(bdec["layer"]),
                    "dr_dec_peak_rho": round(float(bdec["spearman_abs_alpha_flip_lift"]), 3),
                    "dr_lat_peak_lift": round(float(blat["max_flip_lift"]), 4),
                    "dr_lat_peak_layer": str(blat["layer"]),
                    "erasure_cav_peak_lift": round(er_cav_meta["lift"], 4),
                    "erasure_cav_peak_layer": er_cav_meta["layer"],
                    "erasure_cav_c1_over_c0": round(er_cav_meta["ratio"], 2) if np.isfinite(er_cav_meta["ratio"]) else str(er_cav_meta["ratio"]),
                    "erasure_sae_lat_peak_lift": round(er_lat_meta["lift"], 4),
                    "erasure_sae_lat_peak_layer": er_lat_meta["layer"],
                    "erasure_sae_lat_c1_over_c0": round(er_lat_meta["ratio"], 2) if np.isfinite(er_lat_meta["ratio"]) else str(er_lat_meta["ratio"]),
                }
            )

            typ_rows.append(
                [
                    b.short if concept == CONCEPT_ORDER[0] else "",
                    CONCEPT_COMPACT[concept],
                    f"{auc_min:.3f}–{auc_max:.3f}",
                    f"{tcav_sig}/{tcav_tot}",
                    pareto_cell,
                    dr_cell,
                    er_cav_cell,
                    er_lat_cell,
                ]
            )

    full_df = pd.DataFrame(full_rows)
    compact_df = pd.DataFrame(compact_csv_rows)
    full_df.to_csv(tables_dir / "table2_full_by_layer.csv", index=False, encoding="utf-8")
    compact_df.to_csv(tables_dir / "table2_core_comparison.csv", index=False, encoding="utf-8")

    md_df = pd.DataFrame(
        typ_rows,
        columns=[
            "Model",
            "Concept",
            "CAV AUC (range)",
            "TCAV FDR",
            "Pareto CAV Δflip",
            "DR max Δflip (CAV / Dec)",
            "Erasure CAV (c1/c0)",
            "Erasure SAE lat (c1/c0)",
        ],
    )
    (tables_dir / "table2_core_comparison.md").write_text(
        "# Table 2 — Core Comparison: Encoding vs. TCAV vs. Steering vs. Erasure\n\n"
        + _df_to_markdown(md_df)
        + "\n_Full per-layer breakdown (incl. DistilBERT L05 & `SAE_wdec_rank1`) saved in `table2_full_by_layer.csv`._\n",
        encoding="utf-8",
    )

    _write_typst_table(
        path=tables_dir / "table2_core_comparison.typ",
        headers=[
            "Model",
            "Concept",
            "CAV AUC\n(min–max)",
            "TCAV\nFDR",
            "Pareto CAV\nbest Δflip",
            "DR max Δflip\n(C: CAV, D: Dec)",
            "Erasure CAV\nΔflip (c1/c0)",
            "Erasure SAE lat\nΔflip (c1/c0)",
        ],
        rows=typ_rows,
        col_widths=["0.52fr", "0.68fr", "0.94fr", "0.52fr", "1.05fr", "1.28fr", "0.98fr", "1.02fr"],
        aligns=["left", "left", "center", "center", "center", "center", "center", "center"],
        caption=(
            "Cross-model summary of encoding, gradient attribution (TCAV), held-out steering "
            "(Pareto CAV and dose-response peaks), and concept erasure across all target layers "
            "(peak layer in parentheses)."
        ),
        label="tab:core-comparison",
        footnote=(
            "Models: RB = RoBERTa Base, RFT = RoBERTa-FT, DB = DistilBERT Base, DFT = DistilBERT-FT. "
            "TCAV FDR = (layer, class) entries with Benjamini–Hochberg q < 0.05. "
            "Markers: * = lift > 2σ vs. random control; † = all directions hit Pareto fallback; "
            "○ = off-target anomaly (c1 = 0% despite lift ≥ 0.01); ‡ = low specificity (c1/c0 < 2× on lift ≥ 0.05). "
            "For SAE W_dec rank-1 erasure and DistilBERT L05 detail, see Figure 3 and table2_full_by_layer.csv. "
            "All erasure z-scores recomputed numerically (ignoring hardcoded summary_label)."
        ),
        font_size="6.6pt",
        group_every=3,
    )
    return compact_df, full_df


# ---------------------------------------------------------------------------
# Figure 1 — Hero Cross-Model Heatmap (Encoding | Steering | Erasure)
# ---------------------------------------------------------------------------

def plot_fig1_hero_heatmap(
    bundles: List[ModelBundle],
    fig_dir: Path,
    preview_dir: Optional[Path],
    hero_erasure: str = "sae_latent_zero",
) -> None:
    depths = ["Early", "Mid", "Final"]
    row_labels: List[str] = []
    row_keys: List[Tuple[str, str]] = []
    for concept in CONCEPT_ORDER:
        for d in depths:
            row_keys.append((concept, d))
            row_labels.append(f"{CONCEPT_SHORT[concept]} — {d}")

    n_rows = len(row_keys)
    n_cols = len(bundles)
    col_labels = [b.short for b in bundles]

    mat_auc = np.full((n_rows, n_cols), np.nan)
    mat_steer = np.full((n_rows, n_cols), np.nan)
    steer_tags: List[List[str]] = [[""] * n_cols for _ in range(n_rows)]
    mat_erase = np.full((n_rows, n_cols), np.nan)
    erase_tags: List[List[str]] = [[""] * n_cols for _ in range(n_rows)]

    erase_src = "SAE_latent_zero" if hero_erasure == "sae_latent_zero" else "CAV"
    erase_title = "C. Erasure: SAE latent zero\n(Δflip vs. null)" if erase_src == "SAE_latent_zero" else "C. Erasure: CAV rank-1\n(Δflip vs. null)"

    for j, b in enumerate(bundles):
        t2a = b.dfs["table2a_cav_selectivity_length.csv"]
        t5a = b.dfs["table5a_pareto_heldout_steering.csv"]
        t6 = b.dfs["table6_encoding_leverage_erasure.csv"]
        for i, (concept, depth) in enumerate(row_keys):
            lyr = b.depth_map[depth]
            r2 = t2a[(t2a["layer"] == lyr) & (t2a["concept"] == concept)]
            if not r2.empty:
                mat_auc[i, j] = float(r2["roc_auc"].iloc[0])

            r5 = t5a[(t5a["layer"] == lyr) & (t5a["concept"] == concept)]
            if not r5.empty:
                bp = r5.loc[r5["test_flip_lift"].idxmax()]
                lift = float(bp["test_flip_lift"])
                mat_steer[i, j] = lift
                if lift > 2.0 * float(bp["test_rnd_flip_std"]):
                    steer_tags[i][j] = "*"
                elif (r5["selection_status"] == "non_positive_delta_fallback").all():
                    steer_tags[i][j] = "fb"

            r6 = t6[(t6["layer"] == lyr) & (t6["concept"] == concept) & (t6["source"] == erase_src)]
            if not r6.empty:
                rr = r6.iloc[0]
                lift = float(rr["flip_lift_vs_null"])
                z = float(rr["z_vs_null"])
                c1 = float(rr["ablation_flip_c1"])
                ratio = float(rr["c1_over_c0"]) if pd.notna(rr["c1_over_c0"]) else np.nan
                mat_erase[i, j] = lift
                tag = ""
                if (np.isfinite(z) and z > 2.0) or (np.isinf(z) and lift > 0):
                    tag += "*"
                if c1 == 0.0 and lift >= 0.01:
                    tag += "○"
                elif pd.notna(ratio) and ratio < 2.0 and lift >= 0.05:
                    tag += "‡"
                erase_tags[i][j] = tag

    # Custom muted sequential & diverging colormaps
    cmap_auc = LinearSegmentedColormap.from_list("auc_blue", ["#F8FAFC", "#BFDBFE", "#3B82F6", "#1E3A8A"])
    cmap_div = LinearSegmentedColormap.from_list("div_muted", ["#3B82F6", "#F8FAFC", "#DC2626"])

    steer_abs = max(0.08, float(np.nanmax(np.abs(mat_steer))))
    steer_abs = min(0.22, math.ceil(steer_abs * 50) / 50)
    erase_abs = max(0.05, float(np.nanmax(np.abs(mat_erase))))
    erase_abs = min(0.20, math.ceil(erase_abs * 50) / 50)

    fig, axes = plt.subplots(
        1, 3,
        figsize=(PRINT_WIDTH_IN, 3.85),
        sharey=True,
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.0], "wspace": 0.14},
    )

    panels = [
        (axes[0], mat_auc, cmap_auc, None, 0.70, 1.00, "A. Encoding: CAV ROC-AUC\n(linear decodability)", "auc"),
        (axes[1], mat_steer, cmap_div, TwoSlopeNorm(vmin=-steer_abs, vcenter=0.0, vmax=steer_abs), None, None, "B. Steering: Pareto CAV\n(best held-out Δflip)", "steer"),
        (axes[2], mat_erase, cmap_div, TwoSlopeNorm(vmin=-erase_abs, vcenter=0.0, vmax=erase_abs), None, None, erase_title, "erase"),
    ]

    for ax, mat, cmap, norm, vmin, vmax, title, kind in panels:
        im = ax.imshow(mat, aspect="auto", cmap=cmap, norm=norm, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(title, pad=7, fontsize=7.6)
        ax.set_xticks(range(n_cols))
        ax.set_xticklabels(col_labels, fontweight="bold", fontsize=7.2)
        ax.tick_params(axis="x", length=0, pad=4)
        ax.tick_params(axis="y", length=0, pad=4)

        # Crisp concept-block separators
        for sep in [2.5, 5.5]:
            ax.axhline(sep, color="#1F2937", linewidth=1.05)
        for rline in [0.5, 1.5, 3.5, 4.5, 6.5, 7.5]:
            ax.axhline(rline, color="white", linewidth=0.6)
        for cline in np.arange(0.5, n_cols - 0.5, 1.0):
            ax.axvline(cline, color="white", linewidth=0.6)

        for spine in ax.spines.values():
            spine.set_edgecolor("#374151")
            spine.set_linewidth(0.75)

        # Cell text annotations with automatic contrast color
        for i in range(n_rows):
            for j in range(n_cols):
                val = mat[i, j]
                if pd.isna(val):
                    continue
                rgba = im.cmap(im.norm(val))
                luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                tcolor = "white" if luminance < 0.52 else PALETTE["text"]
                if kind == "auc":
                    txt = f"{val:.2f}"
                    fw = "bold" if val >= 0.95 else "normal"
                elif kind == "steer":
                    tag = steer_tags[i][j]
                    txt = f"{val:+.3f}" + ("*" if tag == "*" else "")
                    if tag == "fb":
                        txt += "\n(fb)"
                    fw = "bold" if tag == "*" else "normal"
                else:
                    tag = erase_tags[i][j]
                    txt = f"{val:+.3f}{tag}"
                    fw = "bold" if ("*" in tag and "○" not in tag) else "normal"
                ax.text(j, i, txt, ha="center", va="center", color=tcolor, fontsize=5.8, fontweight=fw)

        cbar = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.055, pad=0.095, aspect=20)
        cbar.ax.tick_params(labelsize=5.8, length=2, pad=2)
        cbar.outline.set_linewidth(0.5)
        if kind == "auc":
            cbar.set_ticks([0.70, 0.80, 0.90, 1.00])
        elif kind == "steer":
            cbar.set_ticks([-steer_abs, 0.0, steer_abs])
            cbar.set_ticklabels([f"{-steer_abs:+.2f}", "0", f"{steer_abs:+.2f}"])
        else:
            cbar.set_ticks([-erase_abs, 0.0, erase_abs])
            cbar.set_ticklabels([f"{-erase_abs:+.2f}", "0", f"{erase_abs:+.2f}"])

    # Layer-alignment y-labels
    axes[0].set_yticks(range(n_rows))
    axes[0].set_yticklabels(row_labels, fontsize=6.6)

    fig.subplots_adjust(left=0.195, right=0.985, top=0.875, bottom=0.15)

    # Compact footer note explaining alignment & symbols
    layer_note_parts = [f"{b.short}: {b.depth_map['Early']}/{b.depth_map['Mid']}/{b.depth_map['Final']}" for b in bundles]
    extra_omitted = [
        f"{b.short} {', '.join(l for l in b.layers_sorted if l not in b.depth_map.values())}"
        for b in bundles
        if any(l not in b.depth_map.values() for l in b.layers_sorted)
    ]
    note = "Depth alignment E/M/F — " + ", ".join(layer_note_parts)
    if extra_omitted:
        note += f" (omitted from 3-row grid: {', '.join(extra_omitted)}; see Fig. 3)."
    note += "  |  * lift > 2σ; fb = both ±α fallback; ○ c1 = 0% anomaly; ‡ c1/c0 < 2×."
    fig.text(0.5, 0.015, note, ha="center", va="bottom", fontsize=5.5, color=PALETTE["muted"])

    fig.savefig(fig_dir / "fig1_hero_heatmap.pdf", bbox_inches="tight", pad_inches=0.04)
    if preview_dir is not None:
        fig.savefig(preview_dir / "fig1_hero_heatmap.png", dpi=260, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2 — Dose-Response Curves (2x2 across models)
# ---------------------------------------------------------------------------

def plot_fig2_dose_response(
    bundles: List[ModelBundle],
    fig_dir: Path,
    preview_dir: Optional[Path],
    concept: str = "has_negation",
    depth: str = "Mid",
    mode: str = "alpha",
) -> None:
    depth_key = depth.strip().capitalize()
    if depth_key not in {"Early", "Mid", "Final"}:
        raise ValueError(f"--fig2-depth must be early|mid|final, got '{depth}'")

    fig, axes = plt.subplots(
        2, 2,
        figsize=(PRINT_WIDTH_IN, 4.45),
        sharex=(mode == "alpha"),
        sharey=True,
        gridspec_kw={"hspace": 0.34, "wspace": 0.14},
    )
    axes_flat = axes.ravel()

    alpha_order = [-4.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 4.0]
    x_positions = {a: idx for idx, a in enumerate(alpha_order)}
    x_ticks = list(range(len(alpha_order)))
    x_labels = ["−4", "−2", "−1", "−0.5", "+0.5", "+1", "+2", "+4"]

    all_y_vals: List[float] = []
    for b in bundles:
        dr = b.dfs["raw_dose_response.csv"]
        lyr = b.depth_map[depth_key]
        sub = dr[(dr["layer"] == lyr) & (dr["concept"] == concept)]
        if not sub.empty:
            all_y_vals.extend(sub["flip_lift"].astype(float).tolist())
    y_min = min(-0.04, float(np.nanmin(all_y_vals)) - 0.025) if all_y_vals else -0.05
    y_max = max(0.12, float(np.nanmax(all_y_vals)) + 0.045) if all_y_vals else 0.30

    for idx, b in enumerate(bundles[:4]):
        ax = axes_flat[idx]
        dr = b.dfs["raw_dose_response.csv"]
        t5b = b.dfs["table5b_dose_response_summary.csv"]
        lyr = b.depth_map[depth_key]
        sub = dr[(dr["layer"] == lyr) & (dr["concept"] == concept)].copy()
        sub_sum = t5b[(t5b["layer"] == lyr) & (t5b["concept"] == concept)].copy()

        ax.axhline(0.0, color="#9CA3AF", linewidth=0.75, linestyle="--", zorder=1)
        ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.55, zorder=0)

        kl_badges: List[str] = []
        for sk, label, color, marker, ls, lw in SERIES_META:
            sd = sub[sub["series_key"] == sk].copy()
            if sd.empty:
                continue
            if mode == "alpha":
                sd = sd[sd["alpha"].isin(alpha_order)].sort_values("alpha")
                xs = [x_positions[float(a)] for a in sd["alpha"]]
                ys = sd["flip_lift"].astype(float).tolist()
                ax.plot(
                    xs, ys,
                    color=color, linestyle=ls, linewidth=lw,
                    marker=marker, markersize=3.8, markeredgewidth=0.4, markeredgecolor="white",
                    label=label, zorder=3 if sk != "matched_latent_ctrl" else 2,
                )
            else:
                sd = sd.sort_values("kl_div")
                ax.plot(
                    sd["kl_div"].astype(float), sd["flip_lift"].astype(float),
                    color=color, linestyle=ls, linewidth=lw,
                    marker=marker, markersize=3.8, markeredgewidth=0.4, markeredgecolor="white",
                    label=label, zorder=3 if sk != "matched_latent_ctrl" else 2,
                )

            if sk in {"cav_add", "sae_dec_add", "sae_latent_add"}:
                sr = sub_sum[sub_sum["series_key"] == sk]
                if not sr.empty:
                    short_m = {"cav_add": "C", "sae_dec_add": "D", "sae_latent_add": "L"}[sk]
                    kl_val = float(sr["kl_at_max_flip_lift"].iloc[0])
                    kl_badges.append(f"{short_m} {kl_val:.2f}")

        if mode == "alpha":
            ax.axvline(3.5, color="#D1D5DB", linewidth=0.75, linestyle=":", zorder=1)
            ax.set_xticks(x_ticks)
            ax.set_xticklabels(x_labels)
            if idx >= 2:
                ax.set_xlabel("Steering dose α (signed, ordinal spacing)")
        else:
            ax.set_xlabel("KL divergence vs. unsteered")

        if idx % 2 == 0:
            ax.set_ylabel("flip_lift (vs. random ctrl)")

        ax.set_ylim(y_min, y_max)
        ax.set_title(f"{b.name} — {lyr} ({b.rel_depth[lyr]:.2f})", pad=5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if kl_badges and mode == "alpha":
            ax.text(
                0.025, 0.96,
                "KL@peak: " + " | ".join(kl_badges),
                transform=ax.transAxes,
                ha="left", va="top", fontsize=5.6, color="#374151",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#F9FAFB", edgecolor="#D1D5DB", linewidth=0.5),
            )

    # Hide unused panels if < 4 models provided
    for idx in range(len(bundles), 4):
        axes_flat[idx].axis("off")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", ncol=4,
        bbox_to_anchor=(0.5, 0.965),
        frameon=True, fontsize=6.7, handlelength=2.2, columnspacing=1.3,
    )
    suptitle = (
        f"Dose-response on {CONCEPT_SHORT[concept]} ({depth_key} aligned layer): "
        + ("flip_lift vs. signed α" if mode == "alpha" else "flip_lift vs. KL divergence")
    )
    fig.suptitle(suptitle, y=1.005, fontsize=8.4, fontweight="bold", color=PALETTE["text"])
    fig.subplots_adjust(left=0.095, right=0.985, top=0.865, bottom=0.105)

    fig.savefig(fig_dir / "fig2_dose_response.pdf", bbox_inches="tight", pad_inches=0.04)
    if preview_dir is not None:
        fig.savefig(preview_dir / "fig2_dose_response.png", dpi=260, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3 — Erasure Dumbbell Comparison (ALL target layers, incl. L05)
# ---------------------------------------------------------------------------

def plot_fig3_erasure_comparison(
    bundles: List[ModelBundle],
    fig_dir: Path,
    preview_dir: Optional[Path],
) -> None:
    # Build y-axis slots covering ALL target layers of every loaded model
    slot_rows: List[Tuple[ModelBundle, str]] = []
    model_bounds: List[Tuple[int, int, str]] = []
    cursor = 0
    for b in bundles:
        start = cursor
        for lyr in b.layers_sorted:
            slot_rows.append((b, lyr))
            cursor += 1
        model_bounds.append((start, cursor - 1, b.short))

    n_slots = len(slot_rows)
    y_positions = np.arange(n_slots)[::-1].astype(float)  # top-to-bottom

    # Compute honest global max x for shared perceptual scale (slightly clipped padding)
    max_x_val = 0.25
    for b in bundles:
        t6 = b.dfs["table6_encoding_leverage_erasure.csv"]
        max_x_val = max(
            max_x_val,
            float(t6["ablation_flip_c1"].max()),
            float(t6["ablation_flip_c0"].max()),
        )
    x_lim_max = min(0.85, math.ceil((max_x_val + 0.04) * 20) / 20)

    fig, axes = plt.subplots(
        1, 3,
        figsize=(PRINT_WIDTH_IN, max(4.3, 0.31 * n_slots + 1.05)),
        sharey=True,
        sharex=True,
        gridspec_kw={"wspace": 0.09},
    )

    for c_idx, concept in enumerate(CONCEPT_ORDER):
        ax = axes[c_idx]
        ax.grid(axis="x", color=PALETTE["grid"], linewidth=0.55, zorder=0)

        # Subtle alternating model background bands + horizontal separators
        for m_i, (s_idx, e_idx, m_short) in enumerate(model_bounds):
            y_top = y_positions[s_idx] + 0.48
            y_bot = y_positions[e_idx] - 0.48
            if m_i % 2 == 1:
                ax.axhspan(y_bot, y_top, color="#F3F4F6", alpha=0.75, zorder=0)
            if m_i > 0:
                ax.axhline(y_top, color="#9CA3AF", linewidth=0.75, zorder=1)

        for s_idx, (b, lyr) in enumerate(slot_rows):
            y_base = y_positions[s_idx]
            t6 = b.dfs["table6_encoding_leverage_erasure.csv"]
            sub = t6[(t6["layer"] == lyr) & (t6["concept"] == concept)]

            for src, _label, color, dy in ERASURE_META:
                rr = sub[sub["source"] == src]
                if rr.empty:
                    continue
                r = rr.iloc[0]
                yy = y_base + dy
                c0 = float(r["ablation_flip_c0"])
                c1 = float(r["ablation_flip_c1"])
                null_m = float(r["null_flip"])
                null_s = float(r["null_flip_std"])
                d_acc = float(r["delta_acc_vs_base"])

                # Null baseline band (+/- 1 std)
                if null_m > 0 or null_s > 0:
                    ax.plot(
                        [max(0.0, null_m - null_s), null_m + null_s],
                        [yy, yy],
                        color="#94A3B8", linewidth=2.6, alpha=0.55, solid_capstyle="butt", zorder=1,
                    )

                # Dumbbell segment c0 -> c1
                ax.plot([c0, c1], [yy, yy], color=color, linewidth=1.25, zorder=2)
                # c=0 (off-target): hollow circle
                ax.scatter(
                    [c0], [yy], s=14,
                    facecolors="white", edgecolors=color, linewidths=0.95, zorder=3,
                )
                # c=1 (on-target): filled circle
                ax.scatter(
                    [c1], [yy], s=16,
                    facecolors=color, edgecolors="white", linewidths=0.35, zorder=4,
                )

                # Flag large task-accuracy drops dynamically (Δacc <= -0.05)
                if src == "SAE_wdec_rank1" and d_acc <= -0.05:
                    x_txt = min(x_lim_max - 0.015, max(c0, c1) + 0.015)
                    ax.text(
                        x_txt, yy, f"{d_acc:+.2f}",
                        fontsize=4.6, color=PALETTE["sae_dec"], fontweight="bold",
                        va="center", ha="left", zorder=5,
                    )

        ax.set_title(CONCEPT_SHORT[concept], pad=6, fontsize=8.0)
        ax.set_xlim(-0.015, x_lim_max)
        ax.set_xlabel("Ablation flip rate")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Y-axis labels: "<SHORT> <LAYER>"
    axes[0].set_yticks(y_positions)
    axes[0].set_yticklabels([f"{b.short} {lyr}" for b, lyr in slot_rows], fontsize=6.4)
    axes[0].tick_params(axis="y", length=0, pad=4)

    # Shared compact legend
    legend_handles = [
        Line2D([0], [0], color=PALETTE["cav"], lw=1.5, marker="o", markersize=4, label="CAV rank-1"),
        Line2D([0], [0], color=PALETTE["sae_lat"], lw=1.5, marker="o", markersize=4, label="SAE latent zero"),
        Line2D([0], [0], color=PALETTE["sae_dec"], lw=1.5, marker="o", markersize=4, label="SAE W_dec rank-1"),
        Line2D([0], [0], color="#374151", lw=0, marker="o", markersize=4.2, markerfacecolor="#374151", label="On-target (c=1)"),
        Line2D([0], [0], color="#374151", lw=0, marker="o", markersize=4.2, markerfacecolor="white", markeredgewidth=1.0, label="Off-target (c=0)"),
        mpatches.Patch(facecolor="#94A3B8", alpha=0.55, label="Null mean ± 1σ"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center", ncol=3,
        bbox_to_anchor=(0.53, 0.968),
        frameon=True, fontsize=6.2, handlelength=1.8, columnspacing=1.2,
    )
    fig.suptitle(
        "Concept erasure across all target layers: on-target (c=1) vs. off-target (c=0) flip rate",
        y=1.005, fontsize=8.3, fontweight="bold", color=PALETTE["text"],
    )
    fig.text(
        0.52, 0.012,
        "Labels next to SAE W_dec rank-1 markers report Δacc vs. base wherever Δacc ≤ −0.05 (e.g., −0.13 = −13 pp). "
        "Note: includes DistilBERT L05.",
        ha="center", va="bottom", fontsize=5.5, color=PALETTE["muted"],
    )
    fig.subplots_adjust(left=0.12, right=0.985, top=0.87, bottom=0.105)

    fig.savefig(fig_dir / "fig3_erasure_comparison.pdf", bbox_inches="tight", pad_inches=0.04)
    if preview_dir is not None:
        fig.savefig(preview_dir / "fig3_erasure_comparison.png", dpi=260, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Optional Extra Diagnostic Figures (--extra-figs)
# ---------------------------------------------------------------------------

def plot_extra_encoding_vs_use(
    bundles: List[ModelBundle],
    fig_dir: Path,
    preview_dir: Optional[Path],
) -> None:
    """Scatter of CAV ROC-AUC vs. erasure flip_lift_vs_null across all layers/concepts."""
    fig, ax = plt.subplots(figsize=(PRINT_WIDTH_IN * 0.88, 3.35))
    ax.axhline(0.0, color="#9CA3AF", lw=0.75, ls="--", zorder=1)
    ax.grid(color=PALETTE["grid"], lw=0.55, zorder=0)

    markers_by_concept = {"has_negation": "o", "has_strong_polarity": "s", "has_contrast": "^"}
    colors_by_model = {
        "RB": "#1F5F99",
        "RFT": "#60A5FA",
        "DB": "#C8521A",
        "DFT": "#1A8A68",
    }

    for b in bundles:
        t2a = b.dfs["table2a_cav_selectivity_length.csv"]
        t6 = b.dfs["table6_encoding_leverage_erasure.csv"]
        c = colors_by_model.get(b.short, "#374151")
        for concept in CONCEPT_ORDER:
            m = markers_by_concept[concept]
            sub = t6[(t6["concept"] == concept) & (t6["source"] == "SAE_latent_zero")].merge(
                t2a[t2a["concept"] == concept][["layer", "roc_auc"]],
                on="layer", how="inner",
            )
            ax.scatter(
                sub["roc_auc"], sub["flip_lift_vs_null"],
                color=c, marker=m, s=34, alpha=0.88, edgecolors="white", linewidths=0.4, zorder=3,
            )

    ax.set_xlabel("CAV ROC-AUC (linear encoding)")
    ax.set_ylabel("SAE_latent_zero erasure lift vs. null")
    ax.set_title("Encoding vs. Causal Necessity (all models, layers incl. L05, concepts)", pad=6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    model_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=colors_by_model.get(b.short, "#374151"), markersize=5.5, label=b.name)
        for b in bundles
    ]
    concept_handles = [
        Line2D([0], [0], marker=markers_by_concept[c], color="w", markerfacecolor="#4B5563", markersize=5.5, label=CONCEPT_SHORT[c])
        for c in CONCEPT_ORDER
    ]
    ax.legend(handles=model_handles + concept_handles, ncol=2, fontsize=6.2, loc="upper left")

    fig.savefig(fig_dir / "fig_extra_encoding_vs_use.pdf", bbox_inches="tight", pad_inches=0.04)
    if preview_dir is not None:
        fig.savefig(preview_dir / "fig_extra_encoding_vs_use.png", dpi=240, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build Typst tables (Table 1 w/o SAE_CONFIG, Table 2; Table 3 omitted) "
                    "and vector PDF figures from Step 11 Artifacts CSVs."
    )
    p.add_argument("--artifacts-root", type=Path, default=Path("Artifacts"),
                   help="Root folder containing model subdirectories (default: ./Artifacts)")
    p.add_argument("--model-dir", action="append", default=[],
                   help="Explicit override 'Display Name=./path/to/model_artifacts' (repeatable)")
    p.add_argument("--out-dir", type=Path, default=Path("report_assets"),
                   help="Output directory for tables/, figures/, and audit_checks.md (default: ./report_assets)")
    p.add_argument("--hero-erasure", choices=["sae_latent_zero", "cav"], default="sae_latent_zero",
                   help="Erasure source plotted in Figure 1 Panel C (default: sae_latent_zero)")
    p.add_argument("--fig2-concept", choices=CONCEPT_ORDER, default="has_negation",
                   help="Concept plotted in Figure 2 (default: has_negation)")
    p.add_argument("--fig2-depth", choices=["early", "mid", "final"], default="mid",
                   help="Aligned depth plotted in Figure 2 (default: mid)")
    p.add_argument("--fig2-mode", choices=["alpha", "kl"], default="alpha",
                   help="Figure 2 x-axis: signed alpha or KL divergence (default: alpha)")
    p.add_argument("--save-png", dest="save_png", action="store_true", default=True,
                   help="Also save PNG previews inside <out-dir>/figures_preview/ (default: enabled)")
    p.add_argument("--no-png", dest="save_png", action="store_false",
                   help="Generate vector PDFs only (skip PNG previews)")
    p.add_argument("--extra-figs", action="store_true", default=False,
                   help="Also generate optional diagnostic fig_extra_encoding_vs_use.pdf")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    _safe_stdout_utf8()
    args = parse_args(argv)
    configure_matplotlib()

    if args.model_dir:
        discovered = _parse_model_dir_overrides(args.model_dir)
    else:
        discovered = _auto_discover_models(args.artifacts_root)

    if not discovered:
        print(
            f"[ERROR] No model artifact folders found under '{args.artifacts_root.resolve()}'.\n"
            "Pass --artifacts-root <path> or explicit --model-dir 'RoBERTa Base=./Artifacts/RoBERTa' flags.",
            file=sys.stderr,
        )
        return 1

    print(f"Discovered {len(discovered)} model(s):")
    for name, short, path in discovered:
        print(f"  - {name} ({short}): {path}")

    audit_log: List[str] = []
    bundles = [load_model_bundle(name, short, path, audit_log) for name, short, path in discovered]

    out_dir: Path = args.out_dir
    tables_dir = out_dir / "tables"
    fig_dir = out_dir / "figures"
    preview_dir: Optional[Path] = (out_dir / "figures_preview") if args.save_png else None
    for d in [tables_dir, fig_dir] + ([preview_dir] if preview_dir else []):
        d.mkdir(parents=True, exist_ok=True)

    # Generate requested assets (Table 1 w/o SAE_CONFIG, Table 2; NO Table 3)
    build_table1(bundles, tables_dir)
    build_table2(bundles, tables_dir)
    plot_fig1_hero_heatmap(bundles, fig_dir, preview_dir, hero_erasure=args.hero_erasure)
    plot_fig2_dose_response(
        bundles, fig_dir, preview_dir,
        concept=args.fig2_concept,
        depth=args.fig2_depth,
        mode=args.fig2_mode,
    )
    plot_fig3_erasure_comparison(bundles, fig_dir, preview_dir)
    if args.extra_figs:
        plot_extra_encoding_vs_use(bundles, fig_dir, preview_dir)

    run_audit_checks(bundles, audit_log, out_dir)

    print(f"\nDone! Assets written to: {out_dir.resolve()}")
    print("  Tables (Table 3 omitted; Table 1 has NO SAE_CONFIG):")
    for fp in sorted(tables_dir.glob("*")):
        print(f"    - tables/{fp.name}")
    print("  Figures (vector PDF):")
    for fp in sorted(fig_dir.glob("*.pdf")):
        print(f"    - figures/{fp.name}")
    if preview_dir:
        print("  PNG previews:")
        for fp in sorted(preview_dir.glob("*.png")):
            print(f"    - figures_preview/{fp.name}")
    print("  Audit report:")
    print("    - audit_checks.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
