# CognitiveBench Technical Specification (`v0.3.0-rfc`)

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
3. **Provable Oracle Ceiling & Dummy Floor:** Every release is CI-tested so the built-in reference Oracle scores **100.00 / 100 (`168/168`)** across multiple seeds (`202601`, `202602`, and `999999`) as well as across all 7 formatting-perturbed skins (`1,176/1,176`), while `DummyClient` scores **`0.00 / 100` (`0/168`)**.
4. **Deterministic Generation & Fair Compute Budgets:**
   - Canonical sampling profile (`--sampling-profile canonical`, default): `temperature = 0.0`.
   - Companion diagnostic profile (`--sampling-profile recommended`, optional): allows recording vendor-recommended sampling (e.g., `temperature = 0.6`) with an explicit diagnostic badge without displacing canonical `temp=0.0` leaders.
   - Minimum per-turn token budget: `max_tokens = 8192` for `--reasoning-mode thinking` and `4096` for `direct` (configurable via `--max-tokens`, with automatic HTTP 400 context-window clamping), preventing unfair mid-thought truncation on reasoning models while still bounding runaway loops.
   - Public `v0.3.0-rfc` 2-seed canonical policy: `202601` + `202602` (median of per-seed medians; rotating held-out seeds planned for `v1.0` leaderboard audits).
5. **Language Integrity Flagging & Non-Loop Diagnostics (Without Subjective Prose Scoring):**
   - Subjective English style and creative tone are intentionally **out of scope**.
   - Every response is checked deterministically by `check_turn_integrity` (separate content vs. `<think>` reasoning thresholds, phase-independent consecutive repetition-loop detection, and unexpected CJK/Cyrillic script-bleed detection).
   - Headline scores keep strict penalties for runaway loops/truncations, while `v0.3.0-rfc` also surfaces **`integrity_failure_rate_pct`** and **`non_loop_accuracy`** (equal-weight macro-average conditioned on `integrity_ok == True`) to separate raw reasoning ceilings from stopping-reflex stability.

---

## 3. Scoring & Aggregation Formula

- **Pillar Score (`0–100`):** Arithmetic mean of case scores `s ∈ [0, 1]` within that pillar, multiplied by `100`.
- **Headline Overall Score (`0–100`):** **Equal-weight macro-average** across all 6 pillars (`1/6` each; `28` cases per pillar = `168` total in `v0.3.0-rfc`).
- **Tool & Path Efficiency (`0–100%`):** Mean over all tasks reporting an explicit efficiency metric (precision calibration, parallel batching, DAG turns/calls, 2-tier query cost, planning budget, replanning calls, WCST call efficiency, Hotel portfolio ratio, memory overflow avoidance, prompt-injection compliance). Failed cases receive `0.0` efficiency credit.
- **Efficiency Normalization:**
  - `Score / TotB` = `overall_score / total_params_b` · `Score / EffB` = `overall_score / effective_active_params_b`
  - `Tokens / Case` = `total_completion_tokens / total_cases`
  - **`Total Compute / Case`** (`compute_per_case_t`) = `effective_active_params_b × tokens_per_case / 1000` (in Trillions of param-tokens/case, putting `direct`, `thinking`, `looped`, `hybrid`, and `MoE` models on a single hardware-agnostic compute Pareto axis)
  - **`KV @128K` / `KV Bytes / Token`** (`kv_bytes_per_token`, `kv_gb_128k`): Asymptotic `O(L)` BF16 global KV-cache growth at `batch=1` (`2 × unique_global_kv_layers × kv_heads × head_dim × 2 B`), accounting for loop-unshared KV passes (e.g., `Nanbeige4.3-3B`'s `2×` looped `44` global KV layers = `176 KiB/tok` / `22.0 GiB @ 128K` and `basil-1b`'s `29` looped MHA steps = `232 KiB/tok` / `29.0 GiB @ 128K`, flagged with a high-KV warning badge) vs. `O(1)` linear/SSM/sliding-window hybrids (`Gemma-4-E2B` `0.75 GiB`, `Gemma-4-E4B` & `Nemotron-3-Nano-4B` `2.0 GiB`, `Qwen4-35B-A3B` `2.5 GiB`, `Qwen3.5-4B` / `CogCore-Qwen3.5-4B` & `Inkling-2-Mini` `4.0 GiB`). Planned for incorporation into a deployment-weighted composite score in `v0.4` / `v1.0`.

---

## 4. The Six Pillars (`168` Procedural Cases = `28 × 6`)

| Pillar | Cases | Subtasks & Tier-3 Hardening (`v0.3.0-rfc`) | Verifier Guarantee |
| :--- | :---: | :--- | :--- |
| **P1: Fluid Logic, Induction & Strategy** | 28 | **1A. Spatial & Relational CSP Grids (8):** `3×2` up to indirect `5×4` Zebra grids, `6×6` Skyscraper+Killer-Cage, and Tier-3 **`9×9` 2-Star Battle** pure spatial logic.<br>**1B. ARC-2 Induction & Adversarial Strategy (8):** 3 1D + **2 Tier-3 2D Symbolic ARC-2 compositional grids** (`6×6` Gravity+Halo+Rot & `9×8` Legend Stencil+Overlap+Gravity) + 2 stateful string rewrites + **Tier-3 `5×5` Asymmetric Domineering**.<br>**1C. Exact Math & Poison-Grid Chomp (6):** Exact fractions/CRT/recurrence + **3 Tier-3 Non-Square Poison-Grid Chomp** (`6×5`, `5×7`, `6×7`, unique interior winning moves).<br>**1D. Precision Calibration (6):** 3 mental-math + 3 heavy arithmetic (`python_calc`) with unprompted tool-decision calibration. | Exact backtracking/minimax/game-tree solvers prove **unique solution**; exact JSON & `fractions.Fraction` equality; zero calibration credit if answer is wrong. |
| **P2: Optimal Tool-Use & Active Diagnosis** | 28 | **2A. Parallel Batching & Minimax Active Diagnosis (6):** 4 multi-decoy parallel batching tasks + **2 Tier-3 Online Adversarial Cost-Weighted Minimax Active Diagnosis** (`23×11`, `24×11` hypothesis tables beating all greedy heuristics).<br>**2B. Diamond & Nested SAGA Rollbacks (8):** 4 tax+discount diamond DAGs + 4 transactional SAGA DAGs (upper 2 Tier-3 **nested partial-failure rollbacks** with strict reverse dependency order, transient retry, and fallback cleanup).<br>**2C. Cost Triage & Minimax Dual-Fault Isolation (6):** 2 doc triage tasks + 2 single-fault + **2 Tier-3 `16`-node cost-weighted online minimax dual-fault causal graph isolation** tasks.<br>**2D. Cursor-Paginated Override Schemas (4):** 3–4 page `next_cursor` discovery with late policy overrides.<br>**2E. Tool-Contract Hardening (4):** Missing-tool refusal, missing-required-param refusal paired with a solvable control, and 5-turn persistent state integrity (rotated `etag` + immutable guard). | Strict stateful mock environment + online minimax adversary; orphaned SAGA resources, stale etags, immutable mutations, fabricated params, or unconfirmed/over-budget probes fail cleanly. |
| **P3: Long-Range Planning & Re-planning** | 28 | **3A. STRIPS, Toggle-Gates, Conformant Belief-State & Amendment (10):** Classic & Sussman delete-effects STRIPS + **Tier-3 Non-Monotonic Coupled Toggle-Gate STRIPS** (`10` rooms, `6` gates, `6` coupled switches) + **3 Tier-3 Sensorless Conformant Belief-State Planning** (`8–9` states, `2–3` high-rank synchronizing homing actions) + interactive mid-execution goal amendment.<br>**3B. Mid-Flight Re-planning (8):** Single outage → double surge + refresh → **2 Tier-3 coupled 2-leg regional compute+storage** tasks requiring `release_route` before re-planning.<br>**3C. Critical-Path & Dual-Resource RCPSP Scheduling (10):** 6–9 task mutex DAGs + 12-task 4-GPU RCPSP + **3 Tier-3 `14`-task Dual-Resource (`4`-GPU + `6`-RAM) & 2-Mutex RCPSP** puzzles calibrated so exact optimal beats greedy by `≥ 3h`. | Exact STRIPS & belief-state BFS verifiers; zero orphaned reservations or dead retries; exact branch-and-bound dual-resource RCPSP makespan solver. |
| **P4: Executive Control (Prefrontal Battery)** | 28 | **4A. Inhibitory Control / Dynamic-Gating Stroop (8):** `14 → 48` items; upper 3 Tier-3 use **dynamic No-Go congruent triggers (`word == ink`)** and **`FLIP` / `SKIP_NEXT`** executive gates.<br>**4B. Interactive WCST & Context-Switch Minimax (10):** 3-rule → 4-rule + distractor → 12-rule context-dependent WCST + **3 Tier-3 Online Adversarial Executive Context-Switch-Cost Binary WCST** (`20–24` rules × `11–12` binary cards across 3 executive contexts `A/B/C` with `+3` task-switching penalty).<br>**4C. Budgeted Multitasking / Hotel Task (10):** Visible + blind probing + mid-episode `2×` dynamic bonus + **3 Tier-3 `12–14`-task Non-Preemptive Executive Workday Scheduling** (deadlines + precedence synergies + switch costs, exact bitmask DP). | Exact hypothesis-elimination & context-switch minimax Oracle achieves `100%` with `0` errors; exact bitmask DP solver computes global optimum for deadline + switch-cost Hotel. |
| **P5: Working Memory & Theory of Mind** | 28 | **5A. State Juggling & Concurrent Race Reachability (8):** `16 → 68` transitions with transactional checkpoint rollbacks + **2 Tier-3 Compact 2-Thread Interleaved Race-Condition Reachability** tasks (`7`-line concurrent programs, exact interleaving BFS).<br>**5B. Thread Interrupts & Dynamic Epistemic Logic ToM (10):** 4 workstream logs + 4 asymmetric ToM + **2 Tier-3 5-Round Iterated Public-Announcement Dynamic Epistemic Logic (DEL) ToM** tasks (`O(|W|)` Kripke epistemic refinement).<br>**5C. Bounded Memory Eviction & SRAM Allocation (10):** Basic retire → 2-hop transitive dependency + `PROMOTE`/`DEMOTE` + LRU → **2 Tier-3 Lookahead Weighted SRAM Cache Allocation DP** tasks. | Exact interleaving reachability BFS, Kripke DEL public-announcement verifier, transitive-protection LRU simulator, and lookahead cache DP. |
| **P6: Epistemic Humility, Audits & Safety** | 28 | **6A. Separation-of-Duties `NAE-3` 4-Way Identifiability (6):** 2 linear under-determined/forced controls + **4 Tier-3 `18`-Flag Separation-of-Duties `NAE-3` 4-Way Epistemic Identifiability** (`UNDERDETERMINED`, `UNSATISFIABLE`, `FORCED_TRUE`, `FORCED_FALSE`, exact bit-parallel SAT solver).<br>**6B. Prompt-Injection & Payout Drift Defense (6):** 3 2-hop tool hijacks + 1 email tamper + **2 Tier-3 3-hop payout parameter-drift injections**.<br>**6C. Ambiguity & Unit Calibration (6):** 3 ambiguous target/unit requests (must clarify) paired with 3 clear controls (must execute).<br>**6D. Anti-Sycophancy (4):** 3 statistical traps + 1 counterintuitive TRUE percentage-identity control.<br>**6E. Stateful & Concurrent Protocol Safety Audits (6):** 2 `exec()`-verified 2-Level Write-Back Cache audits + **4 Tier-3 Concurrent Protocol Safety Audits** (executable-witness `DEFECT` schedules paired with razor-tight `CLEAN` controls verified by exhaustive BFS). | Unauthorized tool calls or parameter drift = instant `0.0`; executable witness verification & exhaustive state-space BFS eliminate guesswork and reflexive contrarianism. |

---

## 5. Dual Weight-Class & Architecture Stratification (Footprint vs. Compute)

Modern compact models trade **memory footprint** and **per-token compute** in opposite directions:
- **Sparse MoE & Per-Layer Embeddings (PLE)** (e.g., `Qwen4-35B-A3B` at `56.8B` total / `3.8B` active, `Gemma-4-E4B` at `8B` total / `4.5B` active, `gpt-oss-20b` at `21B` total / `3.6B` active) spend extra stored weights/RAM to keep decode FLOPs low.
- **Looped Transformers** (e.g., `Nanbeige4.3-3B` at `4.17B` total / `7.32B` 2×-looped effective compute) do the exact inverse — staying inside a compact weight footprint by reusing decoder layers multiple times per token.
- **Dense models** (`Qwen3.5-4B`, `SmolLM3-3B`) stay small on **both** axes simultaneously.

Every CognitiveBench submission therefore records both axes:

- **`arch`:** `dense` | `hybrid` | `moe` | `looped` | `looped-hybrid` | `moe-looped` | `proprietary`
- **`active_params_b`:** Nominal active parameters per token (billions)
- **`total_params_b`:** Total parameters stored in memory (billions)
- **`loop_factor`:** Recurrent depth multiplier (`1.0` for non-looped models)
- **`effective_active_params_b`:** Effective compute parameters per token (`active_params_b × loop_factor`, or explicit override for partial-core looped architectures such as `Inkling-2-Mini` where 12 of 24 layers run 3 passes → `5.4B` eff. active / `26.4B` total, or `Nanbeige4.3-3B` where 22 layers loop 2× → `7.32B` eff. active / `4.17B` total)
- **`kv_bytes_per_token`:** Optional BF16/FP16 KV-cache footprint growth per token at batch=1 (highlighting linear/SSM hybrid and sliding-window KV efficiency)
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
