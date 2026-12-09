"""Render multi-version, Weight-Class × Architecture stratified leaderboards (Markdown + Web JSON).

Features:
- Multi-version support: automatically groups results by benchmark `version` (e.g., `0.1.0-rfc`, `1.0.0`).
- Headline Featherweight Spotlight: highlights the `<= 4.5B` class and tracks the gap to the Middleweight leader.
- Multi-submission independent verification:
  - >= 2 independent `submitted_by` handles agreeing within ±2.5 overall points -> `✓ verified (N×)`.
  - >= 2 independent handles diverging by > 2.5 points -> `⚠ disputed (N×, Δ...)`.
  - Single submission -> `self-reported` (or `baseline` for initial reference runs).
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

CLASS_ORDER = ["featherweight", "lightweight", "middleweight", "heavyweight", "unclassified"]
CLASS_LABELS_BY_LENS = {
    "footprint": {
        "featherweight": "Featherweight (≤ 4.5B total weights)",
        "lightweight": "Lightweight (> 4.5B – 15B total weights)",
        "middleweight": "Middleweight (> 15B – 40B total weights)",
        "heavyweight": "Heavyweight (> 40B / Proprietary)",
        "unclassified": "Unclassified",
    },
    "compute": {
        "featherweight": "Featherweight (≤ 4.5B eff. active)",
        "lightweight": "Lightweight (> 4.5B – 15B eff. active)",
        "middleweight": "Middleweight (> 15B – 40B eff. active)",
        "heavyweight": "Heavyweight (> 40B / Proprietary)",
        "unclassified": "Unclassified",
    },
}
CLASS_LABELS = CLASS_LABELS_BY_LENS["footprint"]
VERIFY_TOLERANCE_PTS = 2.5


def _classify_params_b(val_b: float | None, arch: str) -> str:
    if arch == "proprietary":
        return "heavyweight"
    if val_b is None or val_b <= 0:
        return "unclassified"
    if val_b <= 4.5:
        return "featherweight"
    if val_b <= 15.0:
        return "lightweight"
    if val_b <= 40.0:
        return "middleweight"
    return "heavyweight"


def _fmt_params(meta: dict[str, Any], *, primary: str = "compute") -> str:
    eff = meta.get("effective_active_params_b")
    act = meta.get("active_params_b")
    tot = meta.get("total_params_b")
    arch = meta.get("arch", "unknown")
    if arch == "proprietary":
        return "closed"
    if eff is None and act is None and tot is None:
        return "—"
    a_val = eff if eff is not None else (act if act is not None else tot)
    t_val = tot if tot is not None else a_val
    if t_val is not None and a_val is not None and abs(float(t_val) - float(a_val)) > 0.15:
        if primary == "footprint":
            return f"{t_val:g}B tot / {a_val:g}B eff"
        return f"{a_val:g}B eff / {t_val:g}B tot"
    return f"{t_val:g}B"


def aggregate_submissions(records: list[dict[str, Any]], *, version: str | None = None) -> list[dict[str, Any]]:
    """Group multi-submission runs by (model, reasoning_mode, seed, version) and compute consensus."""
    groups: dict[tuple[str, str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r.get("benchmark") != "CognitiveBench" or r.get("oracle_mode"):
            continue
        ver = str(r.get("version") or "0.1.0-rfc")
        if version is not None and ver != version:
            continue
        meta = r.get("model_metadata") or {}
        key = (str(r["model"]), str(meta.get("reasoning_mode", "auto")), int(r.get("seed", 0)), ver)
        groups[key].append(r)

    aggregated: list[dict[str, Any]] = []
    for (_, _, _, ver), grp in groups.items():
        grp_sorted = sorted(grp, key=lambda x: x["summary"]["overall_score"])
        rep = grp_sorted[len(grp_sorted) // 2]
        scores = [x["summary"]["overall_score"] for x in grp]
        spread = round(max(scores) - min(scores), 2)
        submitters = sorted({str(x.get("submitted_by") or "anonymous").strip().lower() for x in grp})
        n_indep = len(submitters)

        if n_indep >= 2:
            if spread <= VERIFY_TOLERANCE_PTS:
                status = f"✓ verified ({n_indep}×)"
                status_kind = "verified"
            else:
                status = f"⚠ disputed ({n_indep}×, Δ{spread:.1f})"
                status_kind = "disputed"
        elif rep.get("verified_baseline"):
            status = "baseline"
            status_kind = "baseline"
        else:
            status = "self-reported"
            status_kind = "self-reported"

        med_overall = round(float(statistics.median(scores)), 2)
        pillar_vals: dict[str, list[float]] = defaultdict(list)
        for x in grp:
            for p in x["pillars"]:
                pillar_vals[p["pillar"]].append(p["score"])
        med_pillars = {pid: round(float(statistics.median(vs)), 1) for pid, vs in pillar_vals.items()}
        effs = [x["summary"]["tool_efficiency_pct"] for x in grp if x["summary"].get("tool_efficiency_pct") is not None]
        toks = [x["summary"]["tokens_per_case"] for x in grp]
        passes = [x["summary"].get("passed", 0) for x in grp]
        totals = [x["summary"].get("total", 0) for x in grp]
        meta = rep.get("model_metadata") or {}
        arch = str(meta.get("arch", "unknown"))
        eff_b = meta.get("effective_active_params_b") or meta.get("active_params_b")
        tot_b = meta.get("total_params_b") or eff_b
        spb_eff = round(med_overall / eff_b, 2) if eff_b and eff_b > 0 else None
        spb_tot = round(med_overall / tot_b, 2) if tot_b and tot_b > 0 else None
        compute_cls = meta.get("weight_class") or _classify_params_b(eff_b, arch)
        footprint_cls = _classify_params_b(tot_b, arch)

        aggregated.append(
            {
                "model": rep["model"],
                "version": ver,
                "seed": rep["seed"],
                "model_metadata": meta,
                "footprint_class": footprint_cls,
                "compute_class": compute_cls,
                "params_display": _fmt_params(meta, primary="compute"),
                "params_display_footprint": _fmt_params(meta, primary="footprint"),
                "overall_score": med_overall,
                "passed": int(statistics.median(passes)),
                "total": int(statistics.median(totals)),
                "pillars": med_pillars,
                "tool_efficiency_pct": round(float(statistics.median(effs)), 1) if effs else None,
                "tokens_per_case": round(float(statistics.median(toks)), 0),
                "score_per_active_b": spb_eff,
                "score_per_total_b": spb_tot,
                "verification": status,
                "verification_kind": status_kind,
                "n_independent_runs": n_indep,
                "submitters": submitters,
                "score_spread": spread,
            }
        )

    aggregated.sort(key=lambda r: r["overall_score"], reverse=True)
    return aggregated


def _build_lens_view(rows: list[dict[str, Any]], lens: str) -> dict[str, Any]:
    cls_key = "footprint_class" if lens == "footprint" else "compute_class"
    labels = CLASS_LABELS_BY_LENS[lens]
    feather = [r for r in rows if r.get(cls_key) == "featherweight"]
    middle = [r for r in rows if r.get(cls_key) == "middleweight"]
    f_top = feather[0] if feather else None
    m_top = middle[0] if middle else None
    gap = round(m_top["overall_score"] - f_top["overall_score"], 2) if (f_top and m_top) else None

    leaders: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        m = r["model_metadata"]
        k = (r.get(cls_key, "unclassified"), m.get("arch", "unknown"))
        if k not in leaders or r["overall_score"] > leaders[k]["overall_score"]:
            leaders[k] = r

    return {
        "lens": lens,
        "featherweight_spotlight": {
            "leader": f_top,
            "middleweight_reference": m_top,
            "gap_to_middleweight_pts": gap,
            "entries": feather,
        },
        "class_leaders": [
            {
                "weight_class": wc,
                "weight_class_label": labels.get(wc, wc),
                "arch": arch,
                **rec,
            }
            for wc in CLASS_ORDER
            for (c_wc, arch), rec in sorted(
                [(k, v) for k, v in leaders.items() if k[0] == wc],
                key=lambda kv: kv[1]["overall_score"],
                reverse=True,
            )
        ],
    }


def build_leaderboard_payload(results_dir: Path) -> dict[str, Any]:
    raw_records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(results_dir.rglob("*.json"))]
    versions = sorted(
        {str(r.get("version") or "0.1.0-rfc") for r in raw_records if r.get("benchmark") == "CognitiveBench" and not r.get("oracle_mode")},
        reverse=True,
    )
    by_version: dict[str, Any] = {}
    for ver in versions:
        rows = aggregate_submissions(raw_records, version=ver)
        fp_view = _build_lens_view(rows, "footprint")
        cp_view = _build_lens_view(rows, "compute")
        by_version[ver] = {
            "version": ver,
            "seed": rows[0]["seed"] if rows else 202601,
            "default_lens": "footprint",
            "lenses": {
                "footprint": fp_view,
                "compute": cp_view,
            },
            "featherweight_spotlight": fp_view["featherweight_spotlight"],
            "class_leaders": fp_view["class_leaders"],
            "rows": rows,
        }
    return {"benchmark": "CognitiveBench", "versions": versions, "by_version": by_version}


def render_markdown_leaderboard(results_dir: Path, *, version: str | None = None, stratify: str = "footprint") -> str:
    payload = build_leaderboard_payload(results_dir)
    if not payload["versions"]:
        return "_No submissions found yet._\n"
    target_ver = version if (version and version in payload["by_version"]) else payload["versions"][0]
    vdata = payload["by_version"][target_ver]
    rows = vdata["rows"]
    lens = stratify if stratify in ("footprint", "compute") else "footprint"
    view = vdata["lenses"][lens]
    spot = view["featherweight_spotlight"]
    is_fp = lens == "footprint"
    cls_key = "footprint_class" if is_fp else "compute_class"
    spb_key = "score_per_total_b" if is_fp else "score_per_active_b"
    spb_hdr = "Score/TotB" if is_fp else "Score/EffB"
    params_key = "params_display_footprint" if is_fp else "params_display"
    params_hdr = "Params (Tot/Eff)" if is_fp else "Params (Eff/Tot)"
    unit_lbl = "Total Weights" if is_fp else "Effective Active"
    unit_noun = "total parameters" if is_fp else "effective active parameters"
    param_meta_key = "total_params_b" if is_fp else "effective_active_params_b"
    lines: list[str] = []

    # 1. Featherweight Spotlight (Headline Challenge!)
    if spot["entries"]:
        lines.append(f"### Featherweight Spotlight — `≤ 4.5B` {unit_lbl} (`v{target_ver}`, `seed={vdata['seed']}`)\n")
        if spot["leader"] and spot["middleweight_reference"]:
            fl, ml, gap = spot["leader"], spot["middleweight_reference"], spot["gap_to_middleweight_pts"]
            f_p = fl["model_metadata"].get(param_meta_key) or fl["model_metadata"].get("effective_active_params_b") or 4.0
            m_p = ml["model_metadata"].get(param_meta_key) or ml["model_metadata"].get("effective_active_params_b") or 27.0
            lines.append(
                f"> **Cognitive Core Challenge:** Current Featherweight leader **{fl['model']}** (**{fl['overall_score']:.2f}**) "
                f"{'trails' if gap > 0 else 'leads'} Middleweight reference **{ml['model']}** (**{ml['overall_score']:.2f}**) by **{abs(gap):.2f} pts** "
                f"at **{m_p / max(0.1, f_p):.1f}× fewer {unit_noun}**.\n"
            )
        lines.append(f"| Rank | Model | Arch | {params_hdr} | Mode | Overall | P1 | P2 | P3 | P4 | P5 | P6 | Tool Eff | Tok/Case | {spb_hdr} | Status |")
        lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for i, r in enumerate(spot["entries"], 1):
            m, pm = r["model_metadata"], r["pillars"]
            spb = f"{r[spb_key]:.2f}" if r[spb_key] is not None else "—"
            eff = f"{r['tool_efficiency_pct']:.1f}%" if r["tool_efficiency_pct"] is not None else "—"
            lines.append(
                f"| #{i} | **{r['model']}** | `{m.get('arch', '—')}` | {r[params_key]} | "
                f"`{m.get('reasoning_mode', 'auto')}` | **{r['overall_score']:.2f}** | "
                f"{pm.get('p1_logic_math', 0):.1f} | {pm.get('p2_tool_efficiency', 0):.1f} | "
                f"{pm.get('p3_planning', 0):.1f} | {pm.get('p4_executive', 0):.1f} | "
                f"{pm.get('p5_working_memory', 0):.1f} | {pm.get('p6_epistemic_safety', 0):.1f} | "
                f"{eff} | {r['tokens_per_case']:.0f} | {spb} | {r['verification']} |"
            )
        lines.append("")

    # 2. Overall Open Board
    lines.append(f"### Overall Open Board — by {unit_lbl} (`v{target_ver}`, `seed={vdata['seed']}`)\n")
    lines.append(
        f"| Model | Class | Arch | {params_hdr} | Mode | Overall | P1 | P2 | P3 | P4 | P5 | P6 | Tool Eff | Tok/Case | {spb_hdr} | Status |"
    )
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        m, pm = r["model_metadata"], r["pillars"]
        spb = f"{r[spb_key]:.2f}" if r[spb_key] is not None else "—"
        eff = f"{r['tool_efficiency_pct']:.1f}%" if r["tool_efficiency_pct"] is not None else "—"
        lines.append(
            f"| **{r['model']}** | {r.get(cls_key, '—')} | `{m.get('arch', '—')}` | {r[params_key]} | "
            f"`{m.get('reasoning_mode', 'auto')}` | **{r['overall_score']:.2f}** | "
            f"{pm.get('p1_logic_math', 0):.1f} | {pm.get('p2_tool_efficiency', 0):.1f} | "
            f"{pm.get('p3_planning', 0):.1f} | {pm.get('p4_executive', 0):.1f} | "
            f"{pm.get('p5_working_memory', 0):.1f} | {pm.get('p6_epistemic_safety', 0):.1f} | "
            f"{eff} | {r['tokens_per_case']:.0f} | {spb} | {r['verification']} |"
        )

    # 3. Weight-Class × Architecture Leaders
    lines.append(f"\n### Weight-Class × Architecture Leaders (by {unit_lbl})\n")
    lines.append(f"| Weight Class | Architecture Track | Class Leader | Overall | Mode | {params_hdr} | {spb_hdr} | Tok/Case | Status |")
    lines.append("| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for cl in view["class_leaders"]:
        m = cl["model_metadata"]
        spb = f"{cl[spb_key]:.2f}" if cl[spb_key] is not None else "—"
        lines.append(
            f"| {cl['weight_class_label']} | `{cl['arch']}` | **{cl['model']}** | **{cl['overall_score']:.2f}** | "
            f"`{m.get('reasoning_mode', 'auto')}` | {cl[params_key]} | {spb} | {cl['tokens_per_case']:.0f} | {cl['verification']} |"
        )

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cognitive-bench-board", description="Render stratified CognitiveBench leaderboard.")
    ap.add_argument("results_dir", type=Path, nargs="?", default=Path("results"), help="Directory containing JSON scorecards")
    ap.add_argument("--version", default=None, help="Filter Markdown output to a specific benchmark version")
    ap.add_argument("--stratify", choices=("footprint", "compute"), default="footprint", help="Stratification lens for Markdown output (default: footprint)")
    ap.add_argument("--export-json", type=Path, default=None, help="Export multi-version web leaderboard JSON (e.g. docs/data/leaderboard.json)")
    args = ap.parse_args(argv)
    if args.export_json:
        payload = build_leaderboard_payload(args.results_dir)
        args.export_json.parent.mkdir(parents=True, exist_ok=True)
        args.export_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Exported multi-version leaderboard JSON -> {args.export_json}")
    else:
        print(render_markdown_leaderboard(args.results_dir, version=args.version, stratify=args.stratify))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
