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
CLASS_LABELS = {
    "featherweight": "Featherweight (≤ 4.5B eff. active)",
    "lightweight": "Lightweight (> 4.5B – 15B eff. active)",
    "middleweight": "Middleweight (> 15B – 40B eff. active)",
    "heavyweight": "Heavyweight (> 40B / Proprietary)",
    "unclassified": "Unclassified",
}
VERIFY_TOLERANCE_PTS = 2.5


def _fmt_params(meta: dict[str, Any]) -> str:
    eff = meta.get("effective_active_params_b")
    act = meta.get("active_params_b")
    tot = meta.get("total_params_b")
    arch = meta.get("arch", "unknown")
    if arch == "proprietary":
        return "closed"
    if eff is None and act is None:
        return "—"
    a_val = eff if eff is not None else act
    if tot is not None and abs(float(tot) - float(a_val)) > 0.15:
        return f"{a_val:g}B eff / {tot:g}B tot"
    return f"{a_val:g}B"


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
        eff_b = meta.get("effective_active_params_b") or meta.get("active_params_b")
        spb = round(med_overall / eff_b, 2) if eff_b and eff_b > 0 else None

        aggregated.append(
            {
                "model": rep["model"],
                "version": ver,
                "seed": rep["seed"],
                "model_metadata": meta,
                "params_display": _fmt_params(meta),
                "overall_score": med_overall,
                "passed": int(statistics.median(passes)),
                "total": int(statistics.median(totals)),
                "pillars": med_pillars,
                "tool_efficiency_pct": round(float(statistics.median(effs)), 1) if effs else None,
                "tokens_per_case": round(float(statistics.median(toks)), 0),
                "score_per_active_b": spb,
                "verification": status,
                "verification_kind": status_kind,
                "n_independent_runs": n_indep,
                "submitters": submitters,
                "score_spread": spread,
            }
        )

    aggregated.sort(key=lambda r: r["overall_score"], reverse=True)
    return aggregated


def build_leaderboard_payload(results_dir: Path) -> dict[str, Any]:
    raw_records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(results_dir.rglob("*.json"))]
    versions = sorted(
        {str(r.get("version") or "0.1.0-rfc") for r in raw_records if r.get("benchmark") == "CognitiveBench" and not r.get("oracle_mode")},
        reverse=True,
    )
    by_version: dict[str, Any] = {}
    for ver in versions:
        rows = aggregate_submissions(raw_records, version=ver)
        feather = [r for r in rows if (r["model_metadata"].get("weight_class") == "featherweight")]
        middle = [r for r in rows if (r["model_metadata"].get("weight_class") == "middleweight")]
        f_top = feather[0] if feather else None
        m_top = middle[0] if middle else None
        gap = round(m_top["overall_score"] - f_top["overall_score"], 2) if (f_top and m_top) else None

        leaders: dict[tuple[str, str], dict[str, Any]] = {}
        for r in rows:
            m = r["model_metadata"]
            k = (m.get("weight_class", "unclassified"), m.get("arch", "unknown"))
            if k not in leaders or r["overall_score"] > leaders[k]["overall_score"]:
                leaders[k] = r

        by_version[ver] = {
            "version": ver,
            "seed": rows[0]["seed"] if rows else 202601,
            "featherweight_spotlight": {
                "leader": f_top,
                "middleweight_reference": m_top,
                "gap_to_middleweight_pts": gap,
                "entries": feather,
            },
            "rows": rows,
            "class_leaders": [
                {
                    "weight_class": wc,
                    "weight_class_label": CLASS_LABELS.get(wc, wc),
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
    return {"benchmark": "CognitiveBench", "versions": versions, "by_version": by_version}


def render_markdown_leaderboard(results_dir: Path, *, version: str | None = None) -> str:
    payload = build_leaderboard_payload(results_dir)
    if not payload["versions"]:
        return "_No submissions found yet._\n"
    target_ver = version if (version and version in payload["by_version"]) else payload["versions"][0]
    vdata = payload["by_version"][target_ver]
    rows = vdata["rows"]
    spot = vdata["featherweight_spotlight"]
    lines: list[str] = []

    # 1. Featherweight Spotlight (Headline Challenge!)
    if spot["entries"]:
        lines.append(f"### Featherweight Spotlight — `≤ 4.5B` Effective Active (`v{target_ver}`, `seed={vdata['seed']}`)\n")
        if spot["leader"] and spot["middleweight_reference"]:
            fl, ml, gap = spot["leader"], spot["middleweight_reference"], spot["gap_to_middleweight_pts"]
            lines.append(
                f"> **Cognitive Core Challenge:** Current Featherweight leader **{fl['model']}** (**{fl['overall_score']:.2f}**) "
                f"{'trails' if gap > 0 else 'leads'} Middleweight reference **{ml['model']}** (**{ml['overall_score']:.2f}**) by **{abs(gap):.2f} pts** "
                f"at **{ml['model_metadata'].get('effective_active_params_b', 27) / max(0.1, fl['model_metadata'].get('effective_active_params_b', 4)):.1f}× fewer effective active parameters**.\n"
            )
        lines.append("| Rank | Model | Arch | Params (Eff/Tot) | Mode | Overall | P1 | P2 | P3 | P4 | P5 | P6 | Tool Eff | Tok/Case | Score/EffB | Status |")
        lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for i, r in enumerate(spot["entries"], 1):
            m, pm = r["model_metadata"], r["pillars"]
            spb = f"{r['score_per_active_b']:.2f}" if r["score_per_active_b"] is not None else "—"
            eff = f"{r['tool_efficiency_pct']:.1f}%" if r["tool_efficiency_pct"] is not None else "—"
            lines.append(
                f"| #{i} | **{r['model']}** | `{m.get('arch', '—')}` | {r['params_display']} | "
                f"`{m.get('reasoning_mode', 'auto')}` | **{r['overall_score']:.2f}** | "
                f"{pm.get('p1_logic_math', 0):.1f} | {pm.get('p2_tool_efficiency', 0):.1f} | "
                f"{pm.get('p3_planning', 0):.1f} | {pm.get('p4_executive', 0):.1f} | "
                f"{pm.get('p5_working_memory', 0):.1f} | {pm.get('p6_epistemic_safety', 0):.1f} | "
                f"{eff} | {r['tokens_per_case']:.0f} | {spb} | {r['verification']} |"
            )
        lines.append("")

    # 2. Overall Open Board
    lines.append(f"### Overall Open Board (`v{target_ver}`, `seed={vdata['seed']}`)\n")
    lines.append(
        "| Model | Class | Arch | Params (Eff/Tot) | Mode | Overall | P1 | P2 | P3 | P4 | P5 | P6 | Tool Eff | Tok/Case | Score/EffB | Status |"
    )
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        m, pm = r["model_metadata"], r["pillars"]
        spb = f"{r['score_per_active_b']:.2f}" if r["score_per_active_b"] is not None else "—"
        eff = f"{r['tool_efficiency_pct']:.1f}%" if r["tool_efficiency_pct"] is not None else "—"
        lines.append(
            f"| **{r['model']}** | {m.get('weight_class', '—')} | `{m.get('arch', '—')}` | {r['params_display']} | "
            f"`{m.get('reasoning_mode', 'auto')}` | **{r['overall_score']:.2f}** | "
            f"{pm.get('p1_logic_math', 0):.1f} | {pm.get('p2_tool_efficiency', 0):.1f} | "
            f"{pm.get('p3_planning', 0):.1f} | {pm.get('p4_executive', 0):.1f} | "
            f"{pm.get('p5_working_memory', 0):.1f} | {pm.get('p6_epistemic_safety', 0):.1f} | "
            f"{eff} | {r['tokens_per_case']:.0f} | {spb} | {r['verification']} |"
        )

    # 3. Weight-Class × Architecture Leaders
    lines.append("\n### Weight-Class × Architecture Leaders\n")
    lines.append("| Weight Class | Architecture Track | Class Leader | Overall | Mode | Params (Eff/Tot) | Score/EffB | Tok/Case | Status |")
    lines.append("| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for cl in vdata["class_leaders"]:
        m = cl["model_metadata"]
        spb = f"{cl['score_per_active_b']:.2f}" if cl["score_per_active_b"] is not None else "—"
        lines.append(
            f"| {cl['weight_class_label']} | `{cl['arch']}` | **{cl['model']}** | **{cl['overall_score']:.2f}** | "
            f"`{m.get('reasoning_mode', 'auto')}` | {cl['params_display']} | {spb} | {cl['tokens_per_case']:.0f} | {cl['verification']} |"
        )

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cognitive-bench-board", description="Render stratified CognitiveBench leaderboard.")
    ap.add_argument("results_dir", type=Path, nargs="?", default=Path("results"), help="Directory containing JSON scorecards")
    ap.add_argument("--version", default=None, help="Filter Markdown output to a specific benchmark version")
    ap.add_argument("--export-json", type=Path, default=None, help="Export multi-version web leaderboard JSON (e.g. docs/data/leaderboard.json)")
    args = ap.parse_args(argv)
    if args.export_json:
        payload = build_leaderboard_payload(args.results_dir)
        args.export_json.parent.mkdir(parents=True, exist_ok=True)
        args.export_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Exported multi-version leaderboard JSON -> {args.export_json}")
    else:
        print(render_markdown_leaderboard(args.results_dir, version=args.version))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
