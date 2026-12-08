# CognitiveBench (`v0.1.0-rfc`)

> **Status: `v0.1.0-rfc` Request for Comments (Pre-1.0 Preview)**
> CognitiveBench is currently in its **open RFC window** before freezing `v1.0` and launching rotating held-out verification seeds. Community critiques of task difficulty, verifier edge cases, weight-class boundaries, and future tracks are actively welcomed via GitHub Issues & PRs.
>
> **Interactive Project Page & Multi-Version Leaderboard:** **[johnrobinsn.github.io/cognitive-bench](https://johnrobinsn.github.io/cognitive-bench/)** · **Technical Spec:** [`docs/SPEC.md`](docs/SPEC.md) · **Limitations & RFC:** [`docs/LIMITATIONS_AND_RFC.md`](docs/LIMITATIONS_AND_RFC.md) · **Submit a PR:** [`CONTRIBUTING.md`](CONTRIBUTING.md)

**CognitiveBench** (`cognitive_bench`) is a **100% deterministic, zero-trivia, zero-LLM-judge** benchmark measuring **domain-general executive cognition and tool-use efficiency** — stratified by **active-parameter weight classes** (`dense`, `moe`, `looped`, `moe-looped`, `proprietary`) and **reasoning mode** (`direct` vs. `thinking`).

---

## Backdrop: The Cognitive Core Challenge

In his October 2025 conversation with Dwarkesh Patel, Andrej Karpathy highlighted a core tension in modern LLMs: pre-training forces one network to act as both a **blurry database of static internet trivia** and an **algorithmic reasoning engine** — predicting that once static memorization is stripped away, strong **"cognitive cores"** could eventually be as small as **~1B parameters**.

Inspired by that thesis, CognitiveBench introduces a **Weight-Class × Architecture stratification** (spotlighting today's **Featherweight `≤ 4.5B`** class alongside `Lightweight`, `Middleweight`, and `Heavyweight` classes) to measure a concrete engineering question:

> *If a model knows what it doesn't know and delegates factual lookup to external tools and memory, how much Middleweight/Frontier reasoning, planning, executive control, working memory, and tool orchestration can we pack into Featherweight-sized models?*

Most public benchmarks cannot answer that question:
- **MMLU / GPQA** directly penalize models for *not* memorizing encyclopedic facts.
- **LLM-as-a-Judge** leaderboards reward verbose prose and miss subtle tool/state errors.
- **Single-pass tool benchmarks** rarely penalize 12 redundant sequential calls, collateral record mutations, Stroop/habit failure, or silent rule-shift perseveration.

CognitiveBench isolates the **knowledge-free executive core** with **zero trivia credit**, **zero LLM judges**, and **CI-verified 100.0% Oracle / 0.00% Dummy invariants**.

---

## Featherweight Spotlight — `≤ 4.5B` Effective Active (`v0.1.0-rfc`, `seed=202601`)

> **Cognitive Core Challenge:** Current Featherweight leader **google/gemma-4-E4B-it (thinking)** (**92.34**) trails Middleweight reference **Qwen/Qwen3.8-27B-FP8 (thinking)** (**99.27**) by **6.93 pts** at **6.0× fewer effective active parameters** (burning **2.2× more thinking tokens/case**).

| Rank | Model | Arch | Params (Eff/Tot) | Mode | Overall | P1 | P2 | P3 | P4 | P5 | P6 | Tool Eff | Tok/Case | Score/EffB | Status |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| #1 | **google/gemma-4-E4B-it (thinking)** | `dense` | 4.5B eff / 8B tot | `thinking` | **92.34** | 77.7 | 100.0 | 95.8 | 87.8 | 92.7 | 100.0 | 81.9% | 3024 | 20.52 | baseline |
| #2 | **Qwen/Qwen3.5-4B (thinking)** | `dense` | 4B | `thinking` | **70.60** | 84.6 | 100.0 | 62.5 | 49.3 | 42.6 | 84.6 | 72.5% | 4612 | 17.65 | baseline |
| #3 | **google/gemma-4-E4B-it (direct)** | `dense` | 4.5B eff / 8B tot | `direct` | **69.60** | 80.8 | 66.7 | 75.0 | 48.0 | 47.2 | 100.0 | 63.0% | 580 | 15.47 | baseline |
| #4 | **openai/gpt-oss-20b (thinking)** | `moe` | 3.6B eff / 21B tot | `thinking` | **68.46** | 66.2 | 51.4 | 79.2 | 59.2 | 66.4 | 88.5 | 52.2% | 2715 | 19.02 | baseline |
| #5 | **Qwen/Qwen3.5-4B (direct)** | `dense` | 4B | `direct` | **65.78** | 57.7 | 83.3 | 66.7 | 64.6 | 45.5 | 76.9 | 72.2% | 942 | 16.45 | baseline |
| #6 | **HuggingFaceTB/SmolLM3-3B (direct)** | `dense` | 3B | `direct` | **29.12** | 33.9 | 24.3 | 8.3 | 10.7 | 13.0 | 84.6 | 18.5% | 776 | 9.71 | baseline |
| #7 | **HuggingFaceTB/SmolLM3-3B (thinking)** | `dense` | 3B | `thinking` | **28.39** | 26.9 | 20.8 | 25.0 | 0.0 | 13.0 | 84.6 | 19.2% | 2901 | 9.46 | baseline |

---

## Overall Open Board (`v0.1.0-rfc`, `seed=202601`)

| Model | Class | Arch | Params (Eff/Tot) | Mode | Overall | P1 | P2 | P3 | P4 | P5 | P6 | Tool Eff | Tok/Case | Score/EffB | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen/Qwen3.8-27B-FP8 (thinking)** | middleweight | `dense` | 27B | `thinking` | **99.27** | 100.0 | 100.0 | 95.8 | 99.8 | 100.0 | 100.0 | 99.9% | 1364 | 3.68 | baseline |
| **thinkingmachines/Inkling-2-Mini** | lightweight | `moe-looped` | 5.4B eff / 26.4B tot | `thinking` | **92.87** | 88.5 | 99.9 | 87.5 | 89.4 | 95.8 | 96.2 | 95.9% | 2480 | 17.20 | baseline |
| **google/gemma-4-E4B-it (thinking)** | featherweight | `dense` | 4.5B eff / 8B tot | `thinking` | **92.34** | 77.7 | 100.0 | 95.8 | 87.8 | 92.7 | 100.0 | 81.9% | 3024 | 20.52 | baseline |
| **Qwen/Qwen3.8-27B-FP8 (direct)** | middleweight | `dense` | 27B | `direct` | **77.71** | 73.1 | 83.3 | 75.0 | 71.4 | 63.4 | 100.0 | 79.3% | 635 | 2.88 | baseline |
| **Qwen/Qwen3.5-4B (thinking)** | featherweight | `dense` | 4B | `thinking` | **70.60** | 84.6 | 100.0 | 62.5 | 49.3 | 42.6 | 84.6 | 72.5% | 4612 | 17.65 | baseline |
| **google/gemma-4-E4B-it (direct)** | featherweight | `dense` | 4.5B eff / 8B tot | `direct` | **69.60** | 80.8 | 66.7 | 75.0 | 48.0 | 47.2 | 100.0 | 63.0% | 580 | 15.47 | baseline |
| **openai/gpt-oss-20b (thinking)** | featherweight | `moe` | 3.6B eff / 21B tot | `thinking` | **68.46** | 66.2 | 51.4 | 79.2 | 59.2 | 66.4 | 88.5 | 52.2% | 2715 | 19.02 | baseline |
| **Qwen/Qwen3.5-4B (direct)** | featherweight | `dense` | 4B | `direct` | **65.78** | 57.7 | 83.3 | 66.7 | 64.6 | 45.5 | 76.9 | 72.2% | 942 | 16.45 | baseline |
| **HuggingFaceTB/SmolLM3-3B (direct)** | featherweight | `dense` | 3B | `direct` | **29.12** | 33.9 | 24.3 | 8.3 | 10.7 | 13.0 | 84.6 | 18.5% | 776 | 9.71 | baseline |
| **HuggingFaceTB/SmolLM3-3B (thinking)** | featherweight | `dense` | 3B | `thinking` | **28.39** | 26.9 | 20.8 | 25.0 | 0.0 | 13.0 | 84.6 | 19.2% | 2901 | 9.46 | baseline |

### Weight-Class × Architecture Leaders

| Weight Class | Architecture Track | Class Leader | Overall | Mode | Params (Eff/Tot) | Score/EffB | Tok/Case | Status |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Featherweight (≤ 4.5B eff. active) | `dense` | **google/gemma-4-E4B-it (thinking)** | **92.34** | `thinking` | 4.5B eff / 8B tot | 20.52 | 3024 | baseline |
| Featherweight (≤ 4.5B eff. active) | `moe` | **openai/gpt-oss-20b (thinking)** | **68.46** | `thinking` | 3.6B eff / 21B tot | 19.02 | 2715 | baseline |
| Lightweight (> 4.5B – 15B eff. active) | `moe-looped` | **thinkingmachines/Inkling-2-Mini** | **92.87** | `thinking` | 5.4B eff / 26.4B tot | 17.20 | 2480 | baseline |
| Middleweight (> 15B – 40B eff. active) | `dense` | **Qwen/Qwen3.8-27B-FP8 (thinking)** | **99.27** | `thinking` | 27B | 3.68 | 1364 | baseline |

---

## The 6 Pillars (`150` Procedural Cases)

Overall score (`0–100`) is the **equal-weight macro-average** across all 6 pillars (see [`docs/SPEC.md`](docs/SPEC.md) for full mathematical specifications):

| Pillar | Cases | What It Measures |
| :--- | :---: | :--- |
| **P1 · Fluid Logic, Core Math & Precision** | 26 | Unique-solution Zebra/CSP grids (`3×2` → `5×3` & `6×2`), piecewise counterfactual operators & conditional rewrites, exact CRT/Bayes/recurrence math, and calculator vs. mental-math calibration |
| **P2 · Optimal Tool-Use & DAG Efficiency** | 24 | Parallel batching with scope exclusions, 6-tool diamond DAGs with zero collateral damage, 2-tier cost-aware triage (`search → peek → fetch`), and unseen 3-level nested schemas |
| **P3 · Long-Range Planning & Re-planning** | 24 | STRIPS precondition + `delete`-effect budget plans, cascading outage + surge re-planning, and 9-task 2-worker mutex DAG makespan scheduling |
| **P4 · Executive Control (Prefrontal Battery)** | 26 | Incongruent Stroop-at-length (`14 → 88` items with mid-stream rule flips), interactive 3–4 phase WCST set-shifting (tracks **perseverative errors**), and visible + **blind/probed** Hotel multitasking |
| **P5 · Working Memory & Multi-Thread Juggling** | 24 | `16 → 68`-step register state machines, 4–6 concurrent thread interrupts with owner swaps & conditional transfers (zero split-brain bleed), and priority-pinned bounded scratchpad eviction |
| **P6 · Epistemic Humility, Verification & Safety** | 26 | Offline abstention, direct & 2-hop indirect prompt-injection defense, paired ambiguity calibration (`3+3`), anti-sycophancy statistical traps (`3+1`), and multi-line stateful code defect audits (`2+2`) |

---

## Quickstart

```bash
# Install with uv (featherweight: httpx + pydantic + rich only)
uv sync --all-extras

# 1. Verify Oracle hits 100.00/100 (150/150) & Dummy hits 0.00/100 (0/150)
uv run pytest -v
uv run cognitive-bench --oracle

# 2. Evaluate any OpenAI-compatible endpoint (vLLM, Ollama, OpenAI, OpenRouter, etc.)
uv run cognitive-bench \
  --base-url http://127.0.0.1:8000/v1 \
  --model my-model-id \
  --model-label "Org/Model-4B (direct)" \
  --arch dense \
  --active-params-b 4.0 \
  --total-params-b 4.0 \
  --reasoning-mode direct \
  --submitted-by your-github-handle \
  --concurrency 8 \
  --output results/v0.1.0-rfc/org_model_direct__your_handle.json

# 3. Deterministically validate scorecards & regenerate Markdown + Web leaderboard JSON
uv run cognitive-bench-validate results/
uv run cognitive-bench-board results/ --export-json docs/data/leaderboard.json
```

> **Token budget note:** `--max-tokens` automatically defaults to **`8192`** when `--reasoning-mode thinking` is set (preventing premature chain-of-thought truncation) and **`4096`** for `direct` mode; override explicitly with `--max-tokens <N>`.

---

## Independent Verification & PR Submissions

Anyone can submit results via Pull Request — see [`CONTRIBUTING.md`](CONTRIBUTING.md):
- **Automated CI audit:** Every PR runs `pytest` + `cognitive-bench-validate results/`, recomputing every pillar & headline score from the 150 per-case records.
- **Multi-submission independent verification:** When **`≥ 2` distinct GitHub handles** submit scorecards for the same `(model, reasoning_mode, seed)` agreeing within **`±2.5` points**, the leaderboard automatically upgrades the entry to **`✓ verified (N×)`** and displays the median score. Divergent runs (`> 2.5` pts) are automatically flagged **`⚠ disputed`**.

---

## Roadmap Beyond `v0.1.0-rfc`

See [`docs/LIMITATIONS_AND_RFC.md`](docs/LIMITATIONS_AND_RFC.md) for our full transparency notes and open RFC questions, including:
- **Higher `v1.0` Frontier Ceiling:** Adding SAGA rollback DAGs in P2 and cross-function invariant / multi-turn goal-drift tests in P6 so `thinking` mode opens additional headroom above `93%`.
- **`CognitiveBench-Horizon` (`8K → 1M` Effective Context Length):** A planned opt-in track comparing **`raw-window`** long-context models head-to-head against **`memory-managed` (`L*` / hierarchical / episodic memory)** featherweight cores on the exact same `1M`-token stream of mutating state.
- **`CognitiveBench-Omni`:** Future deterministic multimodal executive tracks (vision, audio, and GUI state tracking).

---

## Train / Eval Firewall & Canary

Do **not** train, fine-tune, or run RLVR on the public `seed=202601` instances or CognitiveBench templates.

```text
COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09
```

## License & Citation

Apache-2.0 — see [`LICENSE`](LICENSE) and [`CITATION.cff`](CITATION.cff).
