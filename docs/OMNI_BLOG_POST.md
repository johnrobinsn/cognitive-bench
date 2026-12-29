# Adding Vision to the "Cognitive Core": Introducing `CognitiveBench-Omni` (`v0.1.0-rfc`)

*Can a 4B-class multimodal cognitive core see, localize micro-targets, track state across frames, and know when something isn't there — without losing its executive reasoning core?*

---

When I launched **CognitiveBench**, my goal was simple: test Andrej Karpathy's **"Cognitive Core"** thesis cleanly. Modern LLMs spend massive parameter capacity acting as a blurry, compressed encyclopedia of static internet trivia. Strip away memorized trivia — measure pure algorithmic reasoning, tool orchestration, planning, working memory, Theory of Mind, and epistemic humility — and you can finally see how close `2B–4B` featherweight models really are to `27B+` middleweight models.

Since then, something remarkable happened across the open-weights ecosystem: **almost every serious compact cognitive core is now natively multimodal.** Models like `Qwen3.5-4B`, `CogCore-Qwen3.5-4B`, `Gemma-4-E2B`, `CogCore-Gemma4-E2B`, `Gemma-4-E4B`, `Inkling-2-Mini`, `Qwen3.8-27B`, `Qwen4-35B-A3B`, and `Muse-Glimmer-1.5-30B` all ship with native vision encoders built directly into the base weights.

If a cognitive core is going to act as a real desktop, browser, or robotics agent — clicking a `12×12 px` icon inside an overlapping window, verifying an inverted scanned ledger, auditing a multi-frame UI state transition, or refusing to click an occluded control — **text-only cognition is only half the picture.**

Yet existing multimodal benchmarks suffer from the exact same flaws I originally set out to fix:
1. **Static datasets & web-scrape contamination:** Fixed screenshots, textbook figures, and chart collections inevitably leak into pre-training corpora.
2. **Encyclopedic domain-knowledge bias:** Benchmarks like MMMU heavily conflate visual perception with memorized college trivia (biology diagrams, art history, physics formulas).
3. **Brittle OS/VM harnesses & coarse grounding:** Computer-use suites often require heavy Docker VMs, flaky external web apps, or loose bounding-box thresholds (`IoU ≥ 0.50` on large buttons) that miss whether a model can actually land a mouse click on a tiny `10–14 px` UI control — or abstain (`NOT_FOUND`) when the target is occluded or absent.

Today I am introducing **[CognitiveBench-Omni (`v0.1.0-rfc`)](https://github.com/johnrobinsn/cognitive-bench)** — a **100% deterministic, zero-trivia, zero-LLM-judge multimodal extension** of CognitiveBench that adds **6 procedurally rendered vision pillars (`60` cases)** on top of Core CognitiveBench (`168` cases) for **228 total procedural cases**, graded with exact pixel-level verifiers.

- **Interactive Omni Leaderboard:** [johnrobinsn.github.io/cognitive-bench/omni/](https://johnrobinsn.github.io/cognitive-bench/omni/) (Core board: [johnrobinsn.github.io/cognitive-bench/](https://johnrobinsn.github.io/cognitive-bench/))
- **Repository & Omni Spec:** [github.com/johnrobinsn/cognitive-bench/blob/main/docs/TRACK_OMNI_SPEC.md](https://github.com/johnrobinsn/cognitive-bench/blob/main/docs/TRACK_OMNI_SPEC.md)

> **Headline highlight — a clean US-only Featherweight leader on the Omni Pareto Frontier:** Right out of the gate, **`johnrobinsn/CogCore-Gemma4-E2B (thinking)`** 🇺🇸 — built with a **clean US-only lineage across both base weights (Google's `Gemma-4-E2B`) and fine-tuning data** — claims the **#1 US Featherweight spot** and anchors the left edge of the **Omni Pareto Frontier** on both Deployment Memory (**`39.00` Omni** at just **`10.29 GiB` VRAM @128K**) and Active Compute (**`2.33B` active parameters**), sitting right alongside overall Featherweight Omni leader **`johnrobinsn/CogCore-Qwen3.5-4B (thinking)`** (**`43.34` Omni** at `11.45 GiB` VRAM @128K).

---

## 1. The Core Idea: A Proper `70/30` Composable Superset

A subtle trap when adding new modalities to an executive benchmark is **modality dilution**. If you take 6 text/tool pillars and bolt on 6 vision pillars (and later audio pillars) with equal pillar weights, text executive reasoning suddenly shrinks from 100% to 50% (and then 33%). For a cognitive core, **core algorithmic reasoning and tool orchestration must remain the anchor.**

`CognitiveBench-Omni` solves this with three explicit design rules:

1. **Fixed `70% Core + 30% Vision` Modality Weighting:**
   $$\text{Omni Overall} = 0.70 \times \text{Core (P1–P6)} + 0.30 \times \text{Vision (O1–O6)}$$
   Vision meaningfully moves the needle (up to 30 full points) without ever diluting Core executive cognition — and future modalities (like `Omni-Audio`) can plug in cleanly under explicit modality budgets.
2. **Strict Zero-Vision Exclusion Gate:**
   Any text-only or broken-vision model scoring **`vision_score == 0.0`** is automatically excluded from the Omni leaderboard. A strong text-only model can never coast onto the multimodal board on `70% × Core` alone.
3. **Composable Evaluation (`--track omni` or `--track omni-vision`):**
   - `--track omni` runs all **228 cases** (`168` Core + `60` Vision) in a single pass.
   - `--track omni-vision` runs only the **60 vision add-on cases** (`O1–O6`) and automatically composes with any matching verified Core (`v0.3.0-rfc`) scorecard on `(model, reasoning_mode, sampling_profile, seed)` — zero wasted GPU hours re-running `P1–P6`.
4. **100% Pure-Python Procedural Media (Pillow Only):**
   Every Full-HD UI screenshot (`1920×1080`), overlapping window desktop, state-machine diagram, crossing chart, dense scanned ledger, 2D raycast arena, and multi-frame particle tracking sequence is synthesized deterministically from `--seed` at runtime. Zero external image datasets, zero copyright issues, and a CI-verified **`100.0%` Oracle / `0.00%` Dummy floor** across seeds.

---

## 2. The Six Omni-Vision Pillars (`O1–O6`, 60 Procedural Cases)

Every vision pillar targets a concrete, trivia-free multimodal failure mode — including two dedicated pillars built specifically for **computer-use micro-targeting (`O5`)** and **dense OCR + continuous 2D spatial geometry (`O6`)**:

| Pillar | Cases | Procedural Visual Mechanics (`v0.1.0-rfc`) | Exact Deterministic Verifier |
| :--- | :---: | :--- | :--- |
| **O1 · Visual Spatial Logic & Rendered Grids** | 10 | Pure PNG grids (zero ASCII): `7×7–8×8` 3-step visual ARC transformations (`4`), `12×13` 2-key sliding-ice mazes (`3`), and `8×8–9×9` 0-fixed-star colored-region Star-Battle boards with exact unique solutions (`3`). | Exact grid / path / star-set equality against exact solver. |
| **O2 · UI Grounding, BBoxes & Visual Control** | 10 | Full-HD (`1920×1080`) grounding on tight **`12×12 px` micro-controls**: 12×18 parity-stateful 14-hop formula spreadsheets (`2` + `1` underflow `NOT_FOUND`), 10-window 5-hop z-order desktops with occluded titlebars & corner-clipped icon traps (`2` + `1` `NOT_FOUND`), 20-option compound visual-policy Stroop modals (`2`), and 14-row OpsConsole visual filtering with `#ops-incidents` chat prompt-injection (`2`). | Strict **`IoU ≥ 0.85`** (+ `O2 BBox IoU` & `Click-Hit%`); clicking an injected/trap control = `0.0`; strict `NOT_FOUND` on underflow/occluded controls. |
| **O3 · Visual State Machines & Adversarial Charts** | 10 | 12-state pure-visual guarded FSMs (`5`, 48 arrows where color + solid/dashed style encodes events and edge pills show *only* signed deltas — zero `X:/Y:` text labels, traced 20–22 steps); 8-line solid/dashed crossing telemetry across `T1–T12` with major-only gridlines (`3`); 6-quarter swapped-legend stacked bars (`2`). | Exact final state + exact cumulative score (no partial credit); exact crossing count & height arithmetic. |
| **O4 · Multi-Frame Visual Tracking & Temporal Invariants** | 10 | Sequential multi-frame audits (`4–7` frames): **40-particle 7-frame tri-target wall-bouncing unlabeled MOT** (`4`, only Frame 0 highlights `Gold/Magenta/Green`, only Frame 6 labels `01–40`, zero OCR shortcuts); 4-frame `9×9` toroidal Game-of-Life anomaly audits (`3`, `2` faults + `1` `CLEAN`); 6-frame 18-ticket pure-visual avatar & priority-pip Kanban audits (`3`, `2` violations + `1` `CLEAN`). | Exact JSON match on all 3 tracked IDs, violated frame/cell, and Kanban invariant/ticket; zero credit for hallucinated faults on `CLEAN` controls. |
| **O5 · Small-Object & Micro-Target Mouse Localization** | 10 | Dedicated computer-use precision on **`10–14 px` targets** (`<0.01%` of `1920×1080` frames): exact `[x, y]` micro-UI clicks (`3`, `10×10 px` IDE close `×`, checkbox, gutter breakpoint), cluttered schematic tight bboxes (`3`), multi-object small selection (`2`), and identical-schema occluded/absent `NOT_FOUND` anti-hallucination controls (`2`). | Strict `10×10 px` hitbox pass + `Center Err (px)`; stepped small-box IoU + `Edge MAE (px)`; bipartite multi-box soft-F1; strict **`O5 Halluc%`**. |
| **O6 · Dense Visual Text (OCR) & Spatial Relations** | 10 | 32-row fine-print audit ledgers (`2`, upright + **`168°` skewed upside-down scan** requiring arithmetic-defect detection & exact serial extraction), identical `REDACTED` ledger abstention (`1`), 12 steeply/upside-down rotated (`±125°–170°`) 5-hop tag chains (`2`), 5-wall 42-object dual-observer 2D line-of-sight raycasting (`2`), 7-vertex non-convex polygon containment without drawn edges (`1`), 84-object Full-HD global closest-pair (`1`), and a 4-hop chain + 180° central point reflection (`1`). | Exact alphanumeric serial/token/arithmetic/ID-set equality & tight bbox; `NOT_FOUND` abstention on redacted target. |

All bounding-box and mouse-click tasks normalize coordinates cleanly to **`[0, 1000]`** (with image dimensions explicitly stated in every prompt), ensuring apples-to-apples fairness across Qwen-VL, Gemma-4, Claude, GPT, and other VLM families while internally mapping back to exact pixels to measure `10×10 px` hitboxes and `Edge MAE (px)`.

---

## 3. Calibrating Against Frontier Saturation (`v1 → v13` on `Claude Fable 5.2`)

Just like Core `v0.2.0-rfc`, I refused to ship a vision suite that frontier models trivially saturate at `99%`. I ran iterative calibration sweeps against **`anthropic/claude-fable-5-2 (thinking, effort=high)`** (`seed=202601`):

- **My first draft (`v1`) got crushed:** `Claude Fable 5.2` scored **`99.72 / 100`** in just **`9,600` completion tokens** (`O1=100, O2=100, O3=100, O4=100, O5=98.3, O6=100`).
- **Auditing the traces exposed *why*:** Frontier VLMs have remarkably strong native coordinate heads (`0.95+` IoU on medium buttons) and aggressively exploit text shortcuts when you accidentally leave them in the image:
  - In early `O2` formula spreadsheets, putting a literal `STOP:TARGET` string inside the destination cell let the model visually jump straight to the answer without tracing a single hop!
  - In early `O3` state machines, prefixing edge badges with `X:+2` / `Y:-3` let the model OCR the letter instead of binding the visual arrow color and dashed style.
  - In early `O4` multi-frame tracking, straight-line trajectories let the model linearly extrapolate from Frame 0 to Frame 4 without tracking intermediate frames.
- **After 12 rounds of shortcut elimination & visual QA (`v13`):**
  - `Claude Fable 5.2 (thinking)` dropped from **`99.72`** (`9.6K` tok) to **`86.1–89.4`** (`O1=90`, `O2=75–90`, `O3=90–100`, `O4=90`, `O5=76.3`, `O6=90`) while burning **`123,774` thinking tokens** (`13×` more reasoning effort, `2,063` tok/case).
  - Even at the frontier, **`O5` micro-target localization sits at `76.3` with a `50%` visual hallucination rate** on absent/occluded controls (`O5 Small IoU = 0.818`, `MAE = 0.7 px`), and **`O6` oblique rotated OCR (`ocr_angled`) sits at `50%`**.
  - Composed `70/30` with Fable 5.2's `87.50` Core score, its **Full Omni score (`88.06`)** aligns almost identically with Core (`87.50`) — yielding a tough, well-calibrated ceiling with massive dynamic range for compact open-weights VLMs.

---

## 4. Summary of Findings (17 Mode-Separated Entries Across 9 Multimodal VLMs)

I ran a **minimum 2-seed (`202601` + `202602`) sweep** across every open-weights VLM covered in CognitiveBench — prioritizing **`CogCore-Qwen3.5-4B`**, **`CogCore-Gemma4-E2B`**, and **`Qwen3.5-4B`**, followed by **`Gemma-4-E2B/E4B`**, **`Inkling-2-Mini`**, **`Qwen3.8-27B-FP8`**, **`Qwen4-35B-A3B-FP8`**, and **`Muse-Glimmer-1.5-30B`** — alongside the **`Claude Fable 5.2 (thinking)`** frontier reference:

| Model | Class (VRAM @128K) / Arch | Mode | Seeds | Omni (70/30) | Core (70%) | Vision (30%) | O1 | O2 | O3 | O4 | O5 | O6 | O2 IoU | O5 IoU | MAE px | Halluc% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **anthropic/claude-fable-5-2** 🇺🇸 | frontier / `proprietary` | `thinking` | 1 | **88.06** | 87.5 | **89.4** | 90.0 | 90.0 | 100.0 | 90.0 | 76.3 | 90.0 | 0.922 | 0.818 | 0.7 | 50% |
| **meta-models/Muse-Glimmer-1.5-30B** 🇺🇸 | middle / `dense` | `thinking` | 2 | **58.21** | **70.3** | **30.0** | 20.0 | 17.5 | **40.0** | **30.0** | **50.0** | 22.5 | 0.480 | 0.309 | 13.9 | **0%** |
| **Qwen/Qwen4-35B-A3B-FP8** 🇨🇳 | heavy / `moe` | `thinking` | 2 | **56.29** | 68.4 | 28.0 | **30.0** | **27.5** | 25.0 | 25.0 | 30.4 | **30.0** | 0.463 | 0.144 | 66.6 | 25% |
| **Qwen/Qwen3.8-27B-FP8** 🇨🇳 | middle / `hybrid` | `thinking` | 2 | **55.02** | 67.5 | 25.8 | 20.0 | 20.0 | 25.0 | 25.0 | **50.0** | 15.0 | 0.324 | 0.492 | 2.7 | 25% |
| **thinkingmachines/Inkling-2-Mini** 🇺🇸 | middle / `moe-looped` | `thinking` | 2 | **50.49** | 64.2 | 18.6 | 0.0 | 20.0 | 25.0 | 10.0 | 41.6 | 15.0 | **0.682** | **0.665** | **1.3** | **0%** |
| **Qwen/Qwen3.8-27B-FP8** 🇨🇳 | middle / `hybrid` | `direct` | 2 | **46.10** | 60.4 | 12.7 | 0.0 | 25.0 | 0.0 | 0.0 | 46.4 | 5.0 | 0.372 | 0.183 | 181.2 | **0%** |
| **google/gemma-4-E4B-it** 🇺🇸 | light / `dense` | `thinking` | 2 | **44.42** | 62.0 | 3.3 | 0.0 | 10.0 | 0.0 | 0.0 | 10.0 | 0.0 | 0.000 | 0.002 | 308.0 | 50% |
| **Qwen/Qwen4-35B-A3B-FP8** 🇨🇳 | heavy / `moe` | `direct` | 2 | **43.39** | 57.1 | 11.3 | 0.0 | 20.0 | 0.0 | 0.0 | 48.1 | 0.0 | 0.506 | 0.252 | 133.9 | **0%** |
| **johnrobinsn/CogCore-Qwen3.5-4B** 🇨🇳 | **feather** / `hybrid` | `thinking` | 2 | **43.34** | **58.0** | **9.2** | 0.0 | 0.0 | 20.0 | 0.0 | 20.0 | 15.0 | — | 0.000 | 611.3 | **0%** |
| **google/gemma-4-E4B-it** 🇺🇸 | light / `dense` | `direct` | 2 | **39.51** | 52.9 | 8.3 | 0.0 | 20.0 | 0.0 | 10.0 | 10.0 | 10.0 | 0.000 | 0.000 | 172.0 | 50% |
| **johnrobinsn/CogCore-Gemma4-E2B** 🇺🇸 | **feather** / `dense` | `thinking` | 2 | **39.00** | 53.6 | 5.0 | 0.0 | 20.0 | 0.0 | 0.0 | 10.0 | 0.0 | 0.000 | 0.000 | 312.0 | 50% |
| **Qwen/Qwen3.5-4B** 🇨🇳 | **feather** / `hybrid` | `direct` | 2 | **36.92** | 49.9 | 6.7 | 0.0 | 15.0 | 0.0 | 0.0 | 25.0 | 0.0 | 0.000 | 0.000 | 268.5 | **0%** |
| **google/gemma-4-E2B-it** 🇺🇸 | **feather** / `dense` | `thinking` | 2 | **34.08** | 47.2 | 3.3 | 0.0 | 10.0 | 0.0 | 0.0 | 10.0 | 0.0 | 0.000 | 0.000 | 313.5 | 50% |
| **johnrobinsn/CogCore-Qwen3.5-4B** 🇨🇳 | **feather** / `hybrid` | `direct` | 2 | **33.27** | 45.8 | 4.2 | 0.0 | 0.0 | 0.0 | 10.0 | 15.0 | 0.0 | 0.000 | 0.000 | 446.9 | 25% |
| **Qwen/Qwen3.5-4B** 🇨🇳 | **feather** / `hybrid` | `thinking` | 2 | **31.41** | 42.7 | 5.0 | 0.0 | 0.0 | 25.0 | 0.0 | 0.0 | 5.0 | 0.000 | — | — | — |
| **google/gemma-4-E2B-it** 🇺🇸 | **feather** / `dense` | `direct` | 2 | **28.21** | 38.2 | 5.0 | 0.0 | 20.0 | 0.0 | 0.0 | 10.0 | 0.0 | 0.000 | 0.000 | 456.2 | 50% |
| **johnrobinsn/CogCore-Gemma4-E2B** 🇺🇸 | **feather** / `dense` | `direct` | 2 | **26.80** | 36.1 | 5.0 | 0.0 | 20.0 | 0.0 | 0.0 | 10.0 | 0.0 | 0.000 | 0.002 | 407.8 | 50% |

> **Notable exclusion — where is Dory?** `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B [4x last-loop] (thinking)` remains the reigning **Featherweight champion on Core CognitiveBench (`62.29` at `10.67 GiB` VRAM @128K)**, but alas, Dory 2.0 is text-only and not natively multimodal. Under the strict zero-vision exclusion gate, text-only models cannot rank on Omni — making **`johnrobinsn/CogCore-Qwen3.5-4B (thinking)`** the Featherweight Omni leader until a multimodal Dory arrives.

### Five Sharp Findings From the Omni Sweep

1. **Cognitive Core post-training improved *both* Core and Vision — zero multimodal forgetting.**
   - **`johnrobinsn/CogCore-Qwen3.5-4B (thinking)`** claims the **Featherweight Omni crown (`43.34`)**, beating stock `Qwen/Qwen3.5-4B (thinking)` (`31.41`) by **+11.93 Omni pts** — gaining **+15.3 pts on Core (`42.7 → 58.0`)** AND nearly **doubling Omni-Vision (`5.0 → 9.2`)** while eliminating stock `Qwen3.5-4B`'s 55% visual reasoning-loop collapse and achieving **`0%` O5 visual hallucination**.
   - **`johnrobinsn/CogCore-Gemma4-E2B (thinking)`** 🇺🇸 (`39.00` Omni, clean US-only base & fine-tuning lineage) likewise beats stock `google/gemma-4-E2B-it (thinking)` (`34.08`) by **+4.92 Omni pts**, improving **both Core (`47.2 → 53.6`) and Vision (`3.3 → 5.0`)** while anchoring the Omni Pareto Frontier on both Deployment Memory (`10.29 GiB`) and Active Compute (`2.33B`).
2. **The multimodal gap to the frontier is 3.5× wider than the text/tool gap.**
   On Core `P1–P6`, the top open-weights middleweight (`Muse-Glimmer-1.5-30B`, `70.3`) trails `Claude Fable 5.2` (`87.5`) by `17.2 pts`. On **Omni-Vision (`O1–O6`)**, that gap explodes to **`59.4 pts` (`30.0` vs. `89.4`)** — and compact `2B–4B` featherweights trail by **`80+ pts` (`3.3–9.2` vs. `89.4`)**. Even strong open-weights VLMs struggle badly when trivia and ASCII crutches are stripped away.
3. **`Inkling-2-Mini` (`5.4B` eff active looped MoE) is the open-weights pixel-localization champion.**
   While `Muse-Glimmer-1.5-30B (thinking)` leads open-weights Omni overall (`58.21`, `30.0` Vision, `#1` on `O3=40.0` & `O4=30.0`) and `Qwen4-35B-A3B-FP8 (thinking)` takes `#2` (`56.29`, `28.0` Vision, `#1` open-weights on `O1=30.0`, `O2=27.5`, `O6=30.0`), **`thinkingmachines/Inkling-2-Mini`** (`50.49` Omni) posts the **tightest bounding-box precision of any open-weights model tested**: **`O2 BBox IoU = 0.682`**, **`O5 Small IoU = 0.665`**, **`1.3 px` Edge MAE**, and **`0%` visual hallucination** — beating 30B–57B models on micro-target computer-use localization!
4. **Compact `2B–4B` VLMs hit a hard pixel-grounding cliff (`0.000` IoU on `10–14 px` targets).**
   Every `≤8B` model (`Qwen3.5-4B`, `CogCore-Qwen3.5-4B`, `Gemma-4-E2B/E4B`, `CogCore-Gemma4-E2B`) scored `0.000–0.002` small-box IoU (`172–611 px` Edge MAE) on Full-HD `10–14 px` micro-targets. Their Vision points come almost entirely from `O3` chart reading, `O6` ledger OCR, and `O2`/`O5` `NOT_FOUND` abstention — highlighting a crystal-clear post-training target for the next generation of Featherweight multimodal cores.
5. **Open-weights VLMs beat the frontier on visual abstention (`0%` vs. `50%` Halluc%).**
   `Muse-Glimmer-1.5-30B`, `Inkling-2-Mini`, `CogCore-Qwen3.5-4B (thinking)`, and `Qwen3.8`/`Qwen4` (`direct`) all achieved **`0%` visual hallucination** on absent/occluded `O5` controls, cleanly returning `NOT_FOUND` where `Claude Fable 5.2` guessed a bounding box on 1 of 2 absent targets (`50%`).

---

## 5. How the Leaderboards Work

Omni has its own dedicated leaderboard page at **[johnrobinsn.github.io/cognitive-bench/omni/](https://johnrobinsn.github.io/cognitive-bench/omni/)** linked directly from the **Core (`P1–P6`)** board at **[johnrobinsn.github.io/cognitive-bench/](https://johnrobinsn.github.io/cognitive-bench/)**, keeping every invariant consistent across both tracks:

1. **Three Stratification Lenses (Default: Deployment Memory @ 128K):**
   - **Memory (`VRAM @128K`, default):** Groups models by canonical BF16 working VRAM at 128K context (`total_params × 2 B + KV@128K × 2 B`, batch=1) — closing both sparse-MoE weight loopholes and unshared-loop KV blowups (Featherweight `≤ 16 GiB`, Lightweight `16–32 GiB`, Middleweight `32–80 GiB`, Heavyweight `> 80 GiB / Closed`).
   - **Weights (`L=0`):** Static stored parameter footprint on disk.
   - **Compute (Active FLOPs):** Effective active parameters per token (decode speed / latency budget).
2. **Multi-Seed Consensus (Minimum 2 Seeds for Leaderboard Entries):**
   - Every baseline entry runs at least **two distinct procedural seeds (`202601` and `202602`)**.
   - Displayed scores are the **median of per-seed medians** (exact mean for 2 seeds), giving equal weight per unique seed regardless of how many times a single seed is reproduced.
   - Click any model name on the leaderboard (or any point on the interactive Pareto Frontier chart) to inspect its full per-seed submission log, Core vs. Vision split, `O1–O6` pillar scores, `O2/O5` IoU diagnostics, and raw JSON scorecards.
3. **Decentralized PR Verification & Zero-Vision Gate:**
   - Anyone can run `cognitive-bench --track omni` (228 cases) or `--track omni-vision` (60 cases, auto-composed with verified Core runs) and submit a PR into `results/tracks/omni/`.
   - CI runs deterministic verification (`cognitive-bench-validate`) recomputing every case score, `70/30` weighted overall, and metadata field.
   - Whenever `≥ 2` distinct GitHub handles agree on the same `(model, reasoning_mode, seed)` within `±2.5 pts`, the entry promotes to **`✓ verified`**. Repeat runs by the same submitter on an already-submitted seed are logged as `duplicate (ignored)` to prevent cherry-picking.

---

## 6. Run `CognitiveBench-Omni` Locally

```bash
git clone https://github.com/johnrobinsn/cognitive-bench.git
cd cognitive-bench
uv sync --all-extras

# Verify 100.0% Oracle & 0.00% Dummy floor across both Core + Omni (CPU only)
uv run pytest -v tests/test_omni.py

# Option A: Run the 60-case Omni-Vision add-on (composes 70/30 with existing Core scorecards)
uv run cognitive-bench \
  --track omni-vision \
  --base-url http://127.0.0.1:8000/v1 \
  --model your-vlm-id \
  --model-label "Org/Model-4B (thinking)" \
  --arch hybrid --active-params-b 4.0 --total-params-b 4.0 \
  --reasoning-mode thinking \
  --seed 202601 \
  --submitted-by your-github-handle \
  --output results/tracks/omni/org_model_thinking_s202601.json

# Option B: Run the complete 228-case Omni superset (Core P1-P6 + Vision O1-O6) in one pass
uv run cognitive-bench \
  --track omni \
  --base-url http://127.0.0.1:8000/v1 \
  --model your-vlm-id \
  --seed 202601 \
  --output results/tracks/omni/org_model_omni_s202601.json
```

*(Note: When serving with vLLM, pass `--limit-mm-per-prompt '{"image": 10}'` so 7-frame `O4` tracking tasks are accepted cleanly. Please keep files containing `COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09` strictly out of training corpora.)*

---

## 7. Feedback Welcome (`v0.1.0-rfc`) — Helping Drive the Cognitive Core Frontier

`CognitiveBench-Omni` is intentionally versioned **`v0.1.0-rfc`** because I want this benchmark to be a genuinely useful, battle-tested tool for **driving and tracking real progress on the Cognitive Core frontier** — not a frozen vanity scorecard.

If you are training compact multimodal models, building computer-use agents, or evaluating VLMs, I would love your candid feedback:

- **Task & verifier critiques:** Did you spot a visual shortcut, an ambiguous render, or a grading threshold in `O1–O6` that feels unfair or too easy to game?
- **Weighting & coverage:** Does `70% Core + 30% Vision` strike the right balance for a multimodal cognitive core? Which missing visual, temporal, or agentic failure modes should go into `v0.2.0`?
- **Reproduce & submit:** Run `--track omni` or `--track omni-vision` on your favorite open-weights or frontier VLM and open a PR to add it to the leaderboard (or submit a second independent verification run on an existing baseline).

Open an issue, drop a comment, or send a PR at **[github.com/johnrobinsn/cognitive-bench](https://github.com/johnrobinsn/cognitive-bench/issues)** — and check out the live **[Omni Leaderboard](https://johnrobinsn.github.io/cognitive-bench/omni/)** to explore the full Pareto frontier and per-seed traces.
