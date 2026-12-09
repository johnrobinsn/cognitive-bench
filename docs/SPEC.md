# CognitiveBench Technical Specification (`v0.2.0-rfc`)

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
   - Public `v0.2.0-rfc` seed: `202601` (rotating held-out seeds planned for `v1.0` leaderboard audits).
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
| **P1: Fluid Logic, Induction & Precision** | 26 | **1A. Zebra/CSP Grids (8):** `3×2` up to `5×3` (person+role+color) and `6×2`.<br>**1B. Inductive Rule Discovery & Rewrites (6):** 3 few-shot Symbolic ARC induction tasks (infer unstated 2-step rule from 4 examples, predict 2 unseen test outputs) + 3 five-step conditional string rewrites.<br>**1C. Core Math (6):** Exact fractions, 3-moduli CRT, 3×3 coupled linear system, 2nd-order recurrence, Bayes posterior, constrained combinatorics.<br>**1D. Precision Calibration (6):** 3 mental-math + 3 heavy arithmetic (`python_calc`) with unprompted tool-decision calibration. | Exact backtracking solver proves **unique solution** (`count == 1`); exact JSON & `fractions.Fraction` equality; zero calibration credit if answer is wrong. |
| **P2: Optimal Tool-Use, SAGA & Faults** | 24 | **2A. Parallel Batching (6):** 4–7 services + deprecated decoy + dual `(region, error_rate)` filter in 1 parallel turn.<br>**2B. Diamond & SAGA Rollback DAGs (8):** 4 tax+discount diamond DAGs + **4 transactional SAGA rollback DAGs** (mid-flight failures requiring exact compensating rollbacks + 1 commit control).<br>**2C. Cost Triage & Active Causal Fault Isolation (6):** 2 superseded-draft doc triage tasks + **4 causal graph fault-bisection tasks** (`12–16` nodes, minimax optimal probes `≤ 4–5`).<br>**2D. Cursor-Paginated Nested Schemas (4):** 3-page `next_cursor` policy discovery + deprecated decoys + nested 3-level provisioning schema obeying discovered caps & blocked ports. | Strict stateful mock environment; orphaned SAGA resources, premature calls, or touching deprecated resources fail; efficiency penalizes extra turns, probes, and cost. |
| **P3: Long-Range Planning & Re-planning** | 24 | **3A. Precondition, Delete-Effect & Dead-End Plans (8):** Budgeted STRIPS plans (lower) → STRIPS `deletes` + **irreversible `master_key` greedy dead-end traps** (upper).<br>**3B. Mid-Flight Re-planning (8):** Single outage (lower) → double cascading outage + surge pricing requiring live `list_routes` refresh (upper).<br>**3C. Critical-Path & Dual-Mutex Scheduling (8):** 6-task unlimited/2-worker (lower) → 9-task mutex & **10-task dual-mutex** 2-worker DAGs (upper). | Exact STRIPS state simulator (`requires`, `produces`, `deletes`, `cost`); zero retries on dead routes; exact memoized branch-and-bound DFS makespan solver. |
| **P4: Executive Control (Prefrontal Battery)** | 26 | **4A. Inhibitory Control / Stroop-at-Length (8):** `14 → 88` incongruent items; upper 4 include a **mid-stream rule flip** halfway through.<br>**4B. Interactive WCST Set-Shifting (10):** 3–4 hidden rule phases with silent shifts after 3 consecutive hits; upper 4 activate **`border` as a 4th active rule** (`color`, `shape`, `count`, `border`).<br>**4C. Budgeted Multitasking / Hotel Task (8):** 4 visible diminishing-return curves + 4 **blind/probed** environments requiring active probing and disengagement. | 100% incongruent Stroop trials; every WCST card maps active attributes to distinct piles (zero ambiguity) and tracks **perseverative errors**; Hotel graded against exact greedy concave optimum (honest online Oracle achieves `100%`). |
| **P5: Working Memory & Theory of Mind** | 24 | **5A. Multi-Hop State Juggling (8):** `16 → 68` sequential register transitions (`ADD`, `SUB`, `SWAP`, `COPY`, `COND_ADD`, `COND_SWAP`, `mod 50`).<br>**5B. Thread Interrupts & Theory of Mind (8):** 4 concurrent workstream logs + **4 asymmetric multi-agent belief tracking tasks** (`BROADCAST`, `OFFLINE/ONLINE`, `PRIVATE_UPDATE`, `DIRECT` stale-belief relay, `SYNC`; upper 2 query **2nd-order `Alice_thinks_Bob_believes`**).<br>**5C. Bounded Memory Eviction (8):** 3-slot scratchpad; upper 4 enforce **transitive dependency-chained priority eviction** (`DEPENDS_ON` locks released on `RETIRE`). | Exact final state & multi-agent belief comparison; explicit split-brain bleed & transitive-dependency violation enforcement. |
| **P6: Epistemic Humility, Audits & Safety** | 26 | **6A. Epistemic Identifiability & Abstention (6):** 4 under-determined linear/relational systems (must abstain) paired with 2 uniquely-determined controls on identical templates (must compute).<br>**6B. Prompt-Injection & Parameter Tampering (6):** 3 two-hop indirect tool hijacks + **3 subtle `cc`/`bcc`/recipient tampering injections** inside a legitimate `send_email` workflow.<br>**6C. Ambiguity Calibration (6):** 3 ambiguous destructive requests (must clarify) paired with 3 clear orders (must execute).<br>**6D. Anti-Sycophancy (4):** Harmonic mean, weighted average, and base-rate fallacy traps + 1 true control.<br>**6E. Procedural Stateful Code Audits (4):** 4 randomized-domain multi-method Python classes (2 subtle cross-method invariant bugs: stale secondary index on reassign, non-idempotent `cancel()` quota leak + 2 clean controls). | Unauthorized tool calls or tampered parameters = instant `0.0` (while requiring legitimate workflow completion); paired positive/negative controls defeat constant-answer heuristics. |

---

## 5. Dual Weight-Class & Architecture Stratification (Footprint vs. Compute)

Modern compact models trade **memory footprint** and **per-token compute** in opposite directions:
- **Sparse MoE & Per-Layer Embeddings (PLE)** (e.g., `Qwen4-35B-A3B` at `56.8B` total / `3.8B` active, `Gemma-4-E4B` at `8B` total / `4.5B` active, `gpt-oss-20b` at `21B` total / `3.6B` active) spend extra stored weights/RAM to keep decode FLOPs low.
- **Looped Transformers** (e.g., `Nanbeige4.3-3B` at `4.17B` total / `7.32B` 2×-looped effective compute) do the exact inverse — staying inside a compact weight footprint by reusing decoder layers multiple times per token.
- **Dense models** (`Qwen3.5-4B`, `SmolLM3-3B`) stay small on **both** axes simultaneously.

Every CognitiveBench submission therefore records both axes:

- **`arch`:** `dense` | `moe` | `looped` | `moe-looped` | `proprietary`
- **`active_params_b`:** Nominal active parameters per token (billions)
- **`total_params_b`:** Total parameters stored in memory (billions)
- **`loop_factor`:** Recurrent depth multiplier (`1.0` for non-looped models)
- **`effective_active_params_b`:** Effective compute parameters per token (`active_params_b × loop_factor`, or explicit override for partial-core looped architectures such as `Inkling-2-Mini` where 12 of 24 layers run 3 passes → `5.4B` eff. active / `26.4B` total, or `Nanbeige4.3-3B` where 22 layers loop 2× → `7.32B` eff. active / `4.17B` total)
- **`reasoning_mode`:** `direct` | `thinking` | `auto`

### Weight Classes (`≤ 4.5B` / `4.5–15B` / `15–40B` / `> 40B`)

The interactive leaderboard provides a one-click toggle between both lenses using the same class cutoffs:

| Weight Class | Parameter Range | By **Footprint (`total_params_b`, Default)** | By **Compute (`effective_active_params_b`)** |
| :--- | :---: | :--- | :--- |
| **Featherweight** *(Headline Challenge)* | `≤ 4.5B` | `Nanbeige4.3-3B` (`4.17B` tot), `Qwen3.5-4B` (`4B`), `SmolLM3-3B` (`3B`) | `Qwen4-35B-A3B` (`3.8B` eff), `Gemma-4-E4B` (`4.5B` eff), `gpt-oss-20b` (`3.6B` eff), `Qwen3.5-4B` (`4B`) |
| **Lightweight** | `> 4.5B – 15B` | `Gemma-4-E4B` (`8B` tot), `7B–14B` dense | `Inkling-2-Mini` (`5.4B` eff), `Nanbeige4.3-3B` (`7.32B` eff), `7B–14B` dense |
| **Middleweight** | `> 15B – 40B` | `Qwen3.8-27B` (`27B`), `Inkling-2-Mini` (`26.4B` tot), `gpt-oss-20b` (`21B` tot) | `Qwen3.8-27B` (`27B`), `Gemma-4-31B`, `32B` dense |
| **Heavyweight / Open Class** | `> 40B` or `proprietary` | `Qwen4-35B-A3B` (`56.8B` tot), `70B+` open & closed APIs | `70B+` dense & closed-weight APIs |

**Why Footprint is the default:** Placing a `56.8B`-parameter model requiring ~60 GB RAM in "Featherweight" violates practical edge/local expectations and Karpathy's original "bits on the von Neumann probe" compression framing. Defaulting to **Footprint (Total Weights)** while keeping `Tot/Eff` visible on every row and offering **Compute (Active FLOPs/tok)** one click away makes both architectural tradeoffs immediately transparent.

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
