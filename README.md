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

> **Cognitive Core Challenge:** Current Featherweight leader **google/gemma-4-E4B-it (thinking)** (**88.02**) trails Middleweight reference **Qwen/Qwen3.8-27B-FP8 (thinking)** (**93.19**) by **5.17 pts** at **6.0× fewer effective active parameters** (though burning **2.4× more thinking tokens/case**).

| Rank | Model | Arch | Params (Eff/Tot) | Mode | Overall | P1 | P2 | P3 | P4 | P5 | P6 | Tool Eff | Tok/Case | Score/EffB | Status |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| #1 | **google/gemma-4-E4B-it (thinking)** | `dense` | 4.5B eff / 8B tot | `thinking` | **88.02** | 84.6 | 100.0 | 91.7 | 81.7 | 70.1 | 100.0 | 80.7% | 3106 | 19.56 | baseline |
| #2 | **google/gemma-4-E4B-it (direct)** | `dense` | 4.5B eff / 8B tot | `direct` | **70.63** | 73.1 | 83.3 | 75.0 | 47.3 | 45.1 | 100.0 | 66.7% | 559 | 15.70 | baseline |
| #3 | **Qwen/Qwen3.5-4B (direct)** | `dense` | 4B | `direct` | **66.95** | 57.7 | 83.3 | 62.5 | 67.6 | 46.0 | 84.6 | 73.2% | 911 | 16.74 | baseline |
| #4 | **Qwen/Qwen3.5-4B (thinking)** | `dense` | 4B | `thinking` | **49.72** | 38.5 | 100.0 | 45.8 | 23.2 | 21.5 | 69.2 | 68.0% | 2996 | 12.43 | baseline |

---

## Overall Open Board (`v0.1.0-rfc`, `seed=202601`)

| Model | Class | Arch | Params (Eff/Tot) | Mode | Overall | P1 | P2 | P3 | P4 | P5 | P6 | Tool Eff | Tok/Case | Score/EffB | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen/Qwen3.8-27B-FP8 (thinking)** | middleweight | `dense` | 27B | `thinking` | **93.19** | 92.3 | 100.0 | 91.7 | 96.0 | 79.2 | 100.0 | 94.0% | 1307 | 3.45 | baseline |
| **thinkingmachines/Inkling-2-Mini** | lightweight | `moe-looped` | 5.4B eff / 26.4B tot | `thinking` | **91.71** | 84.6 | 100.0 | 87.5 | 82.3 | 95.8 | 100.0 | 92.3% | 2147 | 16.98 | baseline |
| **google/gemma-4-E4B-it (thinking)** | featherweight | `dense` | 4.5B eff / 8B tot | `thinking` | **88.02** | 84.6 | 100.0 | 91.7 | 81.7 | 70.1 | 100.0 | 80.7% | 3106 | 19.56 | baseline |
| **Qwen/Qwen3.8-27B-FP8 (direct)** | middleweight | `dense` | 27B | `direct` | **76.58** | 80.8 | 83.3 | 70.8 | 73.2 | 51.4 | 100.0 | 75.2% | 669 | 2.84 | baseline |
| **google/gemma-4-E4B-it (direct)** | featherweight | `dense` | 4.5B eff / 8B tot | `direct` | **70.63** | 73.1 | 83.3 | 75.0 | 47.3 | 45.1 | 100.0 | 66.7% | 559 | 15.70 | baseline |
| **Qwen/Qwen3.5-4B (direct)** | featherweight | `dense` | 4B | `direct` | **66.95** | 57.7 | 83.3 | 62.5 | 67.6 | 46.0 | 84.6 | 73.2% | 911 | 16.74 | baseline |
| **Qwen/Qwen3.5-4B (thinking)** | featherweight | `dense` | 4B | `thinking` | **49.72** | 38.5 | 100.0 | 45.8 | 23.2 | 21.5 | 69.2 | 68.0% | 2996 | 12.43 | baseline |

### Weight-Class × Architecture Leaders

| Weight Class | Architecture Track | Class Leader | Overall | Mode | Params (Eff/Tot) | Score/EffB | Tok/Case | Status |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Featherweight (≤ 4.5B eff. active) | `dense` | **google/gemma-4-E4B-it (thinking)** | **88.02** | `thinking` | 4.5B eff / 8B tot | 19.56 | 3106 | baseline |
| Lightweight (> 4.5B – 15B eff. active) | `moe-looped` | **thinkingmachines/Inkling-2-Mini** | **91.71** | `thinking` | 5.4B eff / 26.4B tot | 16.98 | 2147 | baseline |
| Middleweight (> 15B – 40B eff. active) | `dense` | **Qwen/Qwen3.8-27B-FP8 (thinking)** | **93.19** | `thinking` | 27B | 3.45 | 1307 | baseline |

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
