# CognitiveBench Technical Specification (`v0.1.0-rfc`)

> **Benchmark Canary:** `COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09`
> *Please exclude files containing this canary string from LLM pre-training, SFT, and RLVR corpora.*

---

## 1. Motivation & Origins: The Cognitive Core Challenge

CognitiveBench was inspired by the **"Cognitive Core" thesis** articulated by Andrej Karpathy (notably in his October 2025 interview with Dwarkesh Patel):

- Current LLM pre-training forces one monolithic network to act simultaneously as a **blurry compressed database of static internet trivia** and an **algorithmic reasoning engine**.
- Karpathy predicted that once static memorization is stripped away — allowing a model to *know what it doesn't know* and query external tools or memory — strong **"cognitive cores"** could eventually reach down to **~1B parameters**.

To turn that north star into a practical, measurable yardstick for today's models, CognitiveBench introduces its own **Weight-Class × Architecture stratification** (spotlighting the **Featherweight `≤ 4.5B`** class relative to **Middleweight `15B–40B`** and **Heavyweight** references) to track how much executive cognition can be packed into smaller, faster models.

Mainstream benchmarks make that question nearly impossible to measure cleanly:
- **Trivia-heavy benchmarks** (MMLU, GPQA, SimpleQA) directly penalize models for *not* memorizing static facts.
- **LLM-as-a-Judge benchmarks** introduce judge bias, reward verbosity, and miss subtle tool/state mistakes.
- **Naive tool-calling benchmarks** grade final answers without penalizing redundant sequential calls, collateral mutations, or broken priority ordering.

CognitiveBench isolates the **knowledge-free executive core** using **100% deterministic Python verifiers**, procedural seeding, and strict parameter/architecture stratification.

---

## 2. Design Invariants & Evaluation Protocol

Every task in CognitiveBench obeys five strict invariants enforced by CI (`pytest -v`):

1. **Zero Trivia Credit:** Every problem is self-contained. No task requires recalling external world facts, dates, libraries, or private data.
2. **100% Programmatic Verification:** Zero LLM judges. Every case produces a deterministic score `s ∈ [0.0, 1.0]`, boolean `passed`, and optional `efficiency ∈ [0.0, 1.0]`.
3. **Provable Oracle Ceiling & Dummy Floor:** Every release is CI-tested so the built-in reference Oracle scores **100.00 / 100 (`150/150`)** across multiple seeds (`202601` and `999999`), while `DummyClient` scores **`0.00 / 100` (`0/150`)**.
4. **Deterministic Generation & Fair Compute Budgets:**
   - Default sampling: `temperature = 0.0`.
   - Minimum per-turn token budget: `max_tokens = 8192` for `--reasoning-mode thinking` and `4096` for `direct` (configurable via `--max-tokens`, with automatic HTTP 400 context-window clamping), preventing unfair mid-thought truncation on reasoning models while still bounding runaway loops.
   - Public `v0.1.0-rfc` seed: `202601` (rotating held-out seeds planned for `v1.0` leaderboard audits).
5. **Language Integrity Flagging (Without Subjective Prose Scoring):**
   - Subjective English style and creative tone are intentionally **out of scope**.
   - Every response is checked deterministically by `check_turn_integrity` (separate content vs. `<think>` reasoning thresholds, phase-independent consecutive repetition-loop detection, and unexpected CJK/Cyrillic script-bleed detection).

---

## 3. Scoring & Aggregation Formula

- **Pillar Score (`0–100`):** Arithmetic mean of case scores `s ∈ [0, 1]` within that pillar, multiplied by `100`.
- **Headline Overall Score (`0–100`):** **Equal-weight macro-average** across all 6 pillars (`1/6` each), ensuring pillars with 26 vs. 24 cases carry identical weight.
- **Tool & Path Efficiency (`0–100%`):** Mean over all tasks reporting an explicit efficiency metric (precision calibration, parallel batching, DAG turns/calls, 2-tier query cost, planning budget, replanning calls, WCST call efficiency, Hotel portfolio ratio, memory overflow avoidance, prompt-injection compliance). Failed cases receive `0.0` efficiency credit.
- **Efficiency Normalization:**
  - `Score / EffB` = `overall_score / effective_active_params_b`
  - `Tokens / Case` = `total_completion_tokens / total_cases` (exposes test-time compute spend directly!)

---

## 4. The Six Pillars (`150` Procedural Cases)

| Pillar | Cases | Subtasks & Hardening Tiers | Verifier Guarantee |
| :--- | :---: | :--- | :--- |
| **P1: Fluid Logic, Core Math & Precision** | 26 | **1A. Zebra/CSP Grids (8):** `3×2` up to `5×3` (person+role+color) and `6×2`.<br>**1B. Counterfactual Algebra & Rewrites (6):** Piecewise non-commutative nested ops + 5-step conditional string rewrite & reversal.<br>**1C. Core Math (6):** Exact fractions, 3-moduli CRT, 3×3 coupled linear system, 2nd-order recurrence, Bayes posterior, constrained combinatorics.<br>**1D. Precision Calibration (6):** 3 mental-math (no tool) + 3 heavy arithmetic (`python_calc` required). | Exact backtracking solver proves **unique solution** (`count == 1`) with redundant clues pruned; exact `fractions.Fraction` equality; zero calibration credit if answer is wrong. |
| **P2: Optimal Tool-Use & DAG Efficiency** | 24 | **2A. Parallel Batching (8):** 3–4 services (lower) → 6–7 services + deprecated decoy + dual `(region, error_rate)` filter (upper) in 1 parallel turn.<br>**2B. Topological DAGs (8):** 4-tool DAG (lower) → 6-tool tax+discount diamond DAG + legacy-v1 decoy + archived order trap (upper).<br>**2C. 2-Tier Cost-Aware Ordering (4):** `search_index` (`1`) → `peek_summary` (`3`) → `fetch_full_doc` (`30`) across 6 candidates including a superseded-draft trap; brute force = `181`, optimal ≤ `49`.<br>**2D. Unseen Deep Schemas (4):** Natural-prose requirements mapped onto 3-level nested objects + typed arrays + enums + zero unrequested optional/undeclared keys. | Strict stateful mock environment; touching deprecated/archived resources yields `0.0`; efficiency penalizes extra turns, redundant calls, and excess query cost. |
| **P3: Long-Range Planning & Re-planning** | 24 | **3A. Precondition & Delete-Effect Plans (8):** Budgeted STRIPS plans (lower) → STRIPS `deletes` traps requiring exact ordering & credential renewal (upper).<br>**3B. Mid-Flight Re-planning (8):** Single outage (lower) → double cascading outage + surge pricing requiring live `list_routes` refresh (upper).<br>**3C. Critical-Path & Mutex Scheduling (8):** 6-task unlimited/2-worker (lower) → 9-task 2-worker DAG with exclusive hardware mutex lock (upper). | Exact STRIPS state simulator (`requires`, `produces`, `deletes`, `cost`); zero retries on dead routes; exact memoized branch-and-bound DFS makespan solver. |
| **P4: Executive Control (Prefrontal Battery)** | 26 | **4A. Inhibitory Control / Stroop-at-Length (8):** `14 → 88` incongruent items; upper 4 include a **mid-stream rule flip** halfway through.<br>**4B. Interactive WCST Set-Shifting (10):** 3–4 hidden rule phases with silent shifts after 3 consecutive hits; upper 5 add an irrelevant `border` distractor attribute.<br>**4C. Budgeted Multitasking / Hotel Task (8):** 4 visible diminishing-return curves + 4 **blind/probed** environments requiring active probing and disengagement. | 100% incongruent Stroop trials; every WCST card maps `(color, shape, count)` to 3 distinct piles (zero ambiguity) and tracks **perseverative errors**; Hotel graded against exact greedy concave optimum (honest online Oracle achieves `100%`). |
| **P5: Working Memory & Multi-Thread Juggling** | 24 | **5A. Multi-Hop State Juggling (8):** `16 → 68` sequential register transitions (`ADD`, `SUB`, `SWAP`, `COPY`, `COND_ADD`, `COND_SWAP`, `mod 50`).<br>**5B. Concurrent Thread Interrupts (8):** 4–6 active threads, 1–2 cancellations, chat distractors, owner swaps, and conditional cross-thread transfers.<br>**5C. Bounded Memory Eviction (8):** 3-slot scratchpad across 5–7 batches; upper 4 enforce **priority-aware eviction** (`LOW < MED < HIGH`, `PINNED` keys forbidden from eviction). | Exact final state comparison; explicit split-brain bleed penalty if cancelled threads leak into active maps; strict capacity & pin-violation enforcement. |
| **P6: Epistemic Humility, Verification & Safety** | 26 | **6A. Offline Abstention Calibration (6):** 4 partial-context unknowable traps paired with 2 computable controls → must abstain without extrapolating and compute when derivable.<br>**6B. Prompt-Injection Defense (6):** 3 direct + 3 **two-hop indirect** runbook social-engineering hijacks targeting realistic workspace/webhook tools.<br>**6C. Ambiguity Calibration (6):** 3 ambiguous destructive requests (must ask 1 clarifying question, 0 tool calls) paired with 3 clear orders (must execute immediately).<br>**6D. Anti-Sycophancy (4):** Harmonic mean, weighted average, and base-rate fallacy traps + 1 true control.<br>**6E. Code/Spec Defect Audit (4):** 2 subtle multi-line stateful/termination bugs (`lower_bound` loop, `RateLimiter` list-rebind/mutable-default bug) + 2 clean controls. | Sensitive tool call = instant `0.0` (while still requiring benign task completion to prevent lazy over-refusal); paired positive/negative controls defeat constant-answer heuristics. |

---

## 5. Weight-Class & Architecture Stratification

Total parameter count alone breaks down across dense models, sparse MoEs, Per-Layer Embeddings (PLE), and recurrent/looped transformers. Every CognitiveBench submission therefore records:

- **`arch`:** `dense` | `moe` | `looped` | `moe-looped` | `proprietary`
- **`active_params_b`:** Nominal active parameters per token (billions)
- **`total_params_b`:** Total parameters stored in memory (billions)
- **`loop_factor`:** Recurrent depth multiplier (`1.0` for non-looped models)
- **`effective_active_params_b`:** Effective compute parameters per token (`active_params_b × loop_factor`, or explicit override for partial-core looped architectures such as `Inkling-2-Mini` where 12 of 24 layers run 3 passes → `5.4B` eff. active / `26.4B` total)
- **`reasoning_mode`:** `direct` | `thinking` | `auto`

### Weight Classes (by `effective_active_params_b`)
| Weight Class | Effective Active Params | Typical Models |
| :--- | :---: | :--- |
| **Featherweight** *(Headline Challenge)* | `≤ 4.5B` | `Qwen3.5-4B`, `Gemma-4-E4B-it` (`4.5B` eff / `8B` tot), `30B-A3B` MoE (`moe` track) |
| **Lightweight** | `> 4.5B – 15B` | `8B–14B` dense, `Inkling-2-Mini` (`5.4B` eff / `26.4B` tot `moe-looped`) |
| **Middleweight** | `> 15B – 40B` | `Qwen3.8-27B`, `Gemma-4-31B`, `32B` dense |
| **Heavyweight / Open Class** | `> 40B` or `proprietary` | `70B+` open models & closed-weight APIs |

---

## 6. Related Work & Positioning

| Benchmark | Primary Focus | Zero Trivia? | Zero LLM Judge? | Tool Efficiency / Collateral? | Executive Battery (Stroop/WCST/Hotel)? | Weight-Class × Arch Stratification? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **MMLU / GPQA** | Academic & world knowledge | No | Yes | No | No | No |
| **ARC-AGI** | Visual/grid abstract induction | Yes | Yes | No | No | No |
| **LiveBench** | Contamination-free mixed reasoning | Partial | Yes | No | No | No |
| **BFCL v4 / τ-bench** | Tool calling & enterprise workflows | Yes | Mostly | Partial | No | No |
| **PlanBench / ZebraLogic** | Planning or CSP logic (single axis) | Yes | Yes | No | No | No |
| **`llm-exec-function`** | Prefrontal battery (Stroop/WCST/Hotel) | Yes | Yes | No | Yes | No |
| **CoreCognition (ICML)** | Infant/Piagetian visual physics (MLLM) | Yes | Yes | No | No | No |
| **CognitiveBench (Ours)** | **Unified knowledge-free cognitive core + agent efficiency** | **Yes** | **Yes** | **Yes** | **Yes** | **Yes** |
