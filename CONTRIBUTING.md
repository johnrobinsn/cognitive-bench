# Contributing & Submitting to CognitiveBench

CognitiveBench is built to be **community-run and self-verifying** — you do not need maintainer approval to evaluate a model, and every submission is audited deterministically by GitHub Actions CI.

---

## 1. Run CognitiveBench on Your Model

Install once:
```bash
uv sync --all-extras
uv run pytest -v   # confirm Oracle = 100.0% and Dummy = 0.00%
```

Run against any OpenAI-compatible endpoint (`vLLM`, `Ollama`, `OpenRouter`, `OpenAI`, `Together`, etc.):
```bash
uv run cognitive-bench \
  --base-url http://127.0.0.1:8000/v1 \
  --model your-model-id \
  --model-label "Org/Model-Name (direct)" \
  --arch dense \
  --active-params-b 4.0 \
  --total-params-b 4.0 \
  --reasoning-mode direct \
  --seed random \
  --submitted-by your-github-handle \
  --concurrency 8 \
  --output results/v0.3.0-rfc/org_model_direct__your_handle.json
```

> **Seeds & Logging:** Every scorecard logs its exact `seed` and `timestamp_utc` (visible in the clickable **Submission Log** on the dashboard). Pass `--seed random` for a fresh anti-contamination procedural seed, `--seed 202601` to reproduce the canonical public seed, or submit **2 different seeds** (e.g. `202601` + `202602` / `random`) — the leaderboard automatically displays the **median of per-seed medians** (exact mean for 2 seeds, outlier-resistant for 3+ runs).

### Architecture & Parameter Flags (Required for Stratified Weight Classes)
| Flag | Values / Example | Notes |
| :--- | :--- | :--- |
| `--arch` | `dense`, `hybrid`, `moe`, `looped`, `looped-hybrid`, `moe-looped`, `proprietary` | Architecture track for class leaders |
| `--active-params-b` | e.g. `4.0`, `3.4`, `27.0` | Nominal active parameters per token (billions) |
| `--total-params-b` | e.g. `4.0`, `8.0`, `26.4` | Total weights in memory/storage (billions) |
| `--loop-factor` | e.g. `1.0`, `3.0`, `4.0` | Recurrent depth multiplier for looped transformers |
| `--effective-active-params-b` | e.g. `5.4` | Optional override when only a subset of layers loop (e.g., partial-core looped MoE) |
| `--reasoning-mode` | `direct`, `thinking`, `auto` | Separates direct low-latency runs from deliberative reasoning runs |
| `--submitted-by` | `your-github-handle` | Used for multi-submission independent verification |

> **Keep PRs lightweight:** Do **not** pass `--dump-traces` for standard PR scorecards (each scorecard stays ~35 KB). For contested top-of-class submissions, maintainers or reviewers may request a trace bundle attached as a gist or release asset.

---

## 2. Open a Pull Request

1. Save your scorecard under `results/v0.3.0-rfc/<model_slug>__<your_handle>.json`.
2. Regenerate the web leaderboard data and verify locally:
   ```bash
   uv run cognitive-bench-validate results/
   uv run cognitive-bench-board results/ --export-json docs/data/leaderboard.json
   ```
3. Open a PR! GitHub Actions CI automatically verifies:
   - Oracle `100.0%` / Dummy `0.00%` test suite passes.
   - `oracle_mode == false`, a valid positive integer `seed` (logged in the scorecard), and all `168` unique case IDs generated for that seed are present (`150` for archived `v0.1`/`v0.2` runs).
   - Every pillar score and the headline `overall_score` match exact recomputation from the per-case scores (preventing score tampering).
   - `weight_class` matches the declared architecture & effective active parameters.

---

## 3. Multi-Submission Independent Verification

CognitiveBench does **not** require a single central authority to pay for or re-run every model. Instead, trust scales via independent reproduction:

- **1 submission (`self-reported`):** Any PR that passes deterministic CI appears on the board immediately with status `self-reported`.
- **≥ 2 independent GitHub handles (`✓ verified (N×)`):** When two or more distinct `submitted_by` contributors submit scorecards for the exact same `(model, reasoning_mode, seed)` whose overall scores agree within **`±2.5` points**, the leaderboard **automatically upgrades** the entry to **`✓ verified (N×)`** and displays the **median** score across independent runs!
- **Divergence (`⚠ disputed (N×, Δ...)`):** If independent reproductions disagree by more than `2.5` points (e.g., due to quantization mismatch, broken tool-call parser, or cherry-picked settings), the board automatically flags the entry so the community can inspect and resolve the discrepancy.

To independently verify an existing model on the board, simply re-run it with the **exact same `--model-label` and `--reasoning-mode`** and your own `--submitted-by <handle>`!

---

## 4. Proposing Task or Verifier Changes (RFC Window)

During the `v0.3.0-rfc` window, we actively welcome Issues and PRs addressing:
- Verifier edge cases or answer-parsing false negatives (always include a minimal failing trace!).
- Difficulty calibration across Featherweight, Lightweight, Middleweight, and Heavyweight classes.
- Feedback on the deferred **`CognitiveBench-Horizon` (`8K → 1M` Raw vs. Memory-Managed / `L*`)** and **`CognitiveBench-Omni`** companion tracks.

All PRs adding or modifying benchmark tasks **must** maintain **100.0% Oracle pass** and **`< 2.0%` Dummy floor** across both public and alternate seeds.
