# `CognitiveBench-Horizon` Track Specification (`v0.4.0-rfc` Draft)

> **Track ID:** `horizon` (`CognitiveBench-Horizon`)
> **Status:** RFC Design Draft — **`v0.1.0` = pure `raw-window` only**; **`v0.2.0` = vendor-neutral external/hybrid memory**
> **Benchmark Canary:** `COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09`

---

## 1. Motivation: Beyond Static Needle-in-a-Haystack

`CognitiveBench v0.3.0-rfc` introduced **canonical BF16 `VRAM @ 128K`** to expose architectural KV-cache costs. That immediately raises the complementary empirical question:

> *Do compact-KV architectures—**`last_loop` Gated DeltaProduct (`Dory 2.0`)**, **3:1 SWA (`Muse-Glimmer-1.5`)**, **5:1 SWA + KV-sharing (`Gemma-4`)**, and **Gated DeltaNet (`Qwen3.5` / `Qwen3.8`)**—actually **retain executive reasoning accuracy** at `32K → 128K → 512K` tokens, or do fixed-size recurrent states and sliding windows silently decay?*

Standard long-context benchmarks (NIAH, simple RULER retrieval) miss this because retrieval heads can pluck a single static needle out of passive prose. Real agentic horizons involve **mutating state, superseding policy rules, delayed rollbacks, global cross-stream aggregation, and multi-thread aliasing**.

---

## 2. Phased Rollout: Pure `raw-window` First (`v0.1.0`), Vendor-Neutral External Memory Next (`v0.2.0`)

Every `Horizon` task generates a deterministic chronological episode stream `episodes[]` (`2K–4K` tokens per episode) summing to $L \in \{8\text{K}, 32\text{K}, 128\text{K}, 512\text{K}, 1\text{M}\}$ tokens from a single `--seed`, plus a final executive query `Q`.

- **`v0.1.0` (`raw-window` only — zero external memory coupling):** Evaluates bare models + native KV / SWA / DeltaNet / `last_loop` GDP architectures directly. Establishes an unbiased baseline across all models without prescribing any vendor-specific memory tool schema or storage topology.
- **`v0.2.0` (Architecture-Agnostic `hybrid-system` boundary):** Reuses the **exact same `episodes[]` + `Q` streams** behind a completely opaque, system-agnostic contract (either an OpenAI-compatible proxy endpoint or a minimal `ingest(episode) → query(question)` adapter). External memory systems differ fundamentally in structure—some use OS-style tiered caches (`L1/L2/L3` like `CogCache`), others use temporal knowledge graphs (`Zep` / `Graphiti`), episodic vector stores (`Mem0`), agentic self-editing memory (`Letta`), hierarchical summaries, or KV-cache compressors. CognitiveBench must **not** assume an `L1–L3` hierarchy or any specific internal tool schema; it measures only universal black-box observables (accuracy, wall latency, total tokens, and optional self-reported peak GPU VRAM + host RAM).

| Mode (`--horizon-mode`) | Target Version | How Context Is Delivered | What It Measures |
| :--- | :---: | :--- | :--- |
| **`raw-window`** *(default)* | **`v0.1.0`** | Entire $L$-token stream is passed directly inside the prompt window. | Native KV-cache / linear-attention / SWA / looped-state retention, empirical TTFT, and real VRAM scaling. |
| **`hybrid-system`** | **`v0.2.0`** | Stream is passed through an opaque, architecture-agnostic `ingest → query` adapter or OpenAI-compatible proxy (tiered cache, knowledge graph, episodic store, KV compressor, RAG, etc.). | End-to-end effective horizon, wall latency, total tokens, and optional self-reported peak GPU VRAM / host RAM competing on the exact same streams. |

---

## 3. Horizon Tiers & Stream Calibration

- **Standard Tiers (required for full `Horizon-128K` badge):** `8K` (baseline anchor), `32K`, `128K`.
- **Extended Tiers (opt-in):** `512K`, `1M`.
- **Exact Length Calibration:** Procedural stream builders pad between real state events with domain-plausible, zero-trivia synthetic operational logs (e.g., telemetry heartbeats, routine no-op audit lines, decoy threads with near-miss IDs) calibrated so actual token count lands within **`L ± 5%`** under standard BPE tokenizers (`tiktoken` / `o200k` reference).
- **Non-Trivial Placement:** Critical state mutations, amendments, and rollbacks are distributed across **all 5 quintiles** (`0–20%`, `20–40%`, `40–60%`, `60–80%`, `80–100%`) of the window—never clustered only at the start or end.

---

## 4. The Four Procedural Task Families (`24` Cases per Tier = `6 × 4`)

Every task obeys all Core CognitiveBench invariants: **0% trivia**, **100% deterministic Python verifiers**, **provable `100.0` Oracle / `0.0` Dummy**.

| Family | Cases / Tier | Task Mechanics | Why Naive Retrieval / RAG Fails |
| :--- | :---: | :--- | :--- |
| **H1 · Superseding Ledger & Rollback State** | 6 | Interleaved stream of `SET`, `ADD`, `SUB`, `TRANSFER`, `CHECKPOINT <id>`, `ROLLBACK <id>`, and `VOID_TX <tx>` operations across `8–12` coupled accounts. Query asks exact final balances of `3` target accounts. | A late `ROLLBACK` or `VOID_TX` invalidates earlier mutations; retrieving the last `SET` or top-`k` mentions yields wrong sums. |
| **H2 · Rule-Drift & Superseding Policy Graph** | 6 | Operational policies (`R1..R12`) are declared early, patched mid-stream (`AMEND R4`), given conditional exceptions (`EXCEPT WHEN tier=gold`), and selectively repealed (`REPEAL R7`). Query gives a concrete scenario and asks the exact verdict + winning rule ID. | Top-`k` similarity grabs the original un-amended rule text and misses later exceptions or repeals. |
| **H3 · Targeted Conservation & Leak Audit** | 6 | High-volume stream of structured service events (`OPEN`, `CLOSE`, `ALLOC`, `RELEASE`, `BILL`) across `40–60` decoy services, where `1` target service (`Service-Delta`) has `5–8` scattered events across the full window. Query asks exact net balance or the unique leaked resource ID never released. | Solvable by both strong native attention and active external memory, yet breaks naive top-`k` retrieval if even one scattered `RELEASE` or `ALLOC` is missed across `128K–1M`. |
| **H4 · Long-Horizon Entity Aliasing & Epistemic Updates** | 6 | `6–8` interleaved workstreams where projects/codenames are renamed or merged (`Orion → Atlas → merged into Vega`) and decisions are shared in private vs. public channels across the horizon. Query asks current owner/status and which agents know the latest change. | Alias chains break literal keyword search; private-vs-public updates test long-range Theory of Mind. |

---

## 5. Metrics & Leaderboard Columns

| Metric | Definition |
| :--- | :--- |
| **`H@8K` / `H@32K` / `H@128K`** *(+ `512K`, `1M`)* | Equal-weight macro-average (`0–100`) across `H1–H4` at each context length. |
| **`Horizon Score`** | Mean across `8K`, `32K`, and `128K` (standard `128K` track headline). |
| **`Retention @128K`** | `H@128K / H@8K × 100%` — isolates pure long-context decay from base reasoning skill. |
| **`Eff. Horizon (H80)`** | Largest evaluated tier where accuracy remains `≥ 80%` of the model's own `H@8K` score (e.g., `128K`, `32K`, `8K`). |
| **`TTFT @128K` (s)** | Empirical median time-to-first-token at `128K` (captures prefill & linear-vs-quadratic attention cost). |
| **`VRAM @128K` (GiB)** | Canonical BF16 `Weights + KV @128K` (same apples-to-apples envelope as Core `v0.3.0-rfc`). |

---

## 6. Proposed CLI & File Layout

```text
cognitive_bench/tracks/horizon/
  __init__.py
  stream_gen.py      # Token-calibrated procedural stream & distractor builder
  h1_ledger.py       # Superseding ledger & checkpoint rollbacks
  h2_policy.py       # Rule-drift & superseding policy graph
  h3_aggregate.py    # Global aggregation & conservation invariant audit
  h4_aliasing.py     # Multi-hop entity aliasing & epistemic updates
  runner.py          # Tiered raw-window & memory-managed execution loop
```

```bash
# Standard raw-window sweep across 8K, 32K, 128K
cognitive-bench --track horizon --horizon-mode raw-window --tiers 8k 32k 128k \
  --base-url http://127.0.0.1:8000/v1 --model ... --seed 202601 \
  --output results/tracks/horizon/v0.4.0-rfc/model_s202601.json
```

---

## 7. Open Design Questions Before Implementation

1. **Tier Scope for v1 Launch:** Start with **`8K / 32K / 128K`** (`16` or `24` cases per tier = `48–72` total cases per seed) so a local `96 GiB` GPU finishes a full Horizon sweep in `~20–35 min`, with `512K / 1M` as optional extended tiers?
2. **`memory-managed` Reference Harness:** Should we ship a simple, open reference `memory-managed` tool harness (e.g., `append_note`, `search_notes`, `kv_set/get`, `list_keys`) right inside `cognitive_bench/tracks/horizon/memory_env.py` so any model can test both `raw-window` and `memory-managed` out of the box?
3. **Budgeting Multi-Turn vs. Single-Shot:** For `raw-window`, keep `H1–H4` strictly single-turn (one prefill + one reasoning/answer turn, zero extra prefill amplification) so `128K` runs stay fast and affordable on both local GPUs and frontier APIs?
