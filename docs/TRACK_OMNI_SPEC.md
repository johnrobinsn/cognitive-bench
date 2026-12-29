# `CognitiveBench-Omni` Track Specification (`v0.4.0-rfc` Draft)

> **Track ID:** `omni` (proper superset: `P1–P6 + O1–O6`, `228` cases, **`70%` Core + `30%` Vision**) & `omni-vision` (composable vision add-on: `O1–O6`, `60` cases)
> **Status:** Implemented (`v0.1.0-rfc` — `Omni-Vision` live; `Omni-Audio` deferred)
> **Benchmark Canary:** `COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09`

---

## 1. Motivation: Pure Procedural Multimodal Executive Cognition

Most modern compact cognitive cores are already natively multimodal—**`Muse-Glimmer-1.5-30B`** (vision + video), **`Qwen3.5-4B` / `CogCore-Qwen3.5-4B`** (vision), and **`Gemma-4-E2B`** (vision + native audio)—while text-only cores like **`Dory 2.0`** stay on Core + Horizon + Reflex.

Yet public multimodal benchmarks (MMMU, ChartQA, OSWorld, ScreenSpot) suffer from three chronic flaws:
1. **Static datasets & web-scrape contamination** (fixed screenshots and textbook figures leak into pre-training).
2. **Heavy trivia / domain-knowledge bias** (e.g., identifying biology diagrams or famous landmarks).
3. **Brittle VM/OS harness overhead** (heavy Docker images, flaky external apps, non-deterministic rendering).

**`CognitiveBench-Omni`** is a **proper composable superset** of Core CognitiveBench (`P1–P6`) that extends Core's exact design invariants to multimodal perception, pixel-accurate computer-use localization, and visual anti-hallucination:
- **Core-Anchored Composable Superset (`70%` Core + `30%` Vision):**
  - `--track omni` runs all **`228` cases** (`168` Core `P1–P6` + `60` Omni-Vision `O1–O6`) in one shot.
  - **Fixed Modality Weighting:** `Omni Overall = 0.70 × Core (P1–P6) + 0.30 × Vision (O1–O6)`. Weighting Core at `70%` keeps core text/tool executive cognition as the anchor of a cognitive core and prevents adding specialized vision (or future audio) pillars from diluting Core.
  - `--track omni-vision` runs only the **`60` vision add-on cases** (`O1–O6`), allowing models with already-verified Core scorecards (`202601`, `202602`) to compose into the `12`-pillar Omni leaderboard without re-running `P1–P6`.
  - **Strict Multimodal Eligibility Gate:** Only models with **both** Core (`P1–P6`) and Vision (`O1–O6`) — **and `vision_score > 0.0`** — qualify for the Omni leaderboard. Any text-only model or broken/zero-vision model (`vision_score == 0.0`) is automatically excluded from the Omni board so it cannot rank on `70% × Core` alone.
- **100% Procedurally Generated Media in Pure Python (`Pillow` only for `Omni-Vision`):** Every grid, synthetic app UI screenshot, IDE workspace, state diagram, chart, schematic, and multi-frame diff is synthesized deterministically from `--seed` at runtime. Zero external datasets, zero copyright issues, zero contamination.
- **0% Trivia, 100% Exact Verifiers:** Exact ground-truth pixel hitboxes (`1 px` precision), board states, state-machine transitions, and multi-frame diffs—guaranteeing **`100.0` Oracle / `0.0` Dummy** invariants.
- **Future Audio Extension (`Omni-Audio`):** Deferred until deterministic cross-OS audio synthesis is locked; will plug in cleanly as an additional composable module without forcing re-runs of `P1–P6` or `O1–O5`.

---

## 2. Sub-Track A: `Omni-Vision` (`60` Procedural Cases = `10 × 6` Pillars)

All images are rendered cleanly as crisp PNGs (`820×860` up to Full-HD `1920×1080`, deterministic fonts & anti-aliased vector primitives) and sent via standard OpenAI/Anthropic multimodal image content blocks (`data:image/png;base64,...`).

| Pillar | Cases | Procedural Task Mechanics (Frontier-Calibrated) | Exact Deterministic Verifier |
| :--- | :---: | :--- | :--- |
| **O1 · Visual Spatial Logic & Rendered Grids** | 10 | Procedurally rendered PNGs (no ASCII text!) of:<br>• `7×7`–`8×8` 3-step compositional visual ARC/Raven transformation grids (`4`)<br>• `12×13` 2-key sliding-ice obstacle mazes (`3`)<br>• `8×8`–`9×9` 0-fixed-star colored-region Star-Battle boards with exact unique solutions (`3`) | Exact structured JSON grid / path / star-set equality against exact solver. |
| **O2 · Synthetic App UI Grounding & Visual Control** | 10 | Full-HD (`1920×1080`, `1600×960`, `1440×920`) UI grounding on tight **`12×12 px` micro-controls** (`[x1, y1, x2, y2]` normalized `[0, 1000]`):<br>• **12×18 Parity-Stateful Formula-Routing Spreadsheets (`2` + `1` underflow `NOT_FOUND`):** Trace 14 visual hops updating `acc` (parity flips `GREEN/RED` branch rule) to locate the terminal `12×12 px` cell checkbox.<br>• **10-Window Cascaded Z-Order Desktop (`2` + `1` corner-clipped `NOT_FOUND`):** Follow 5-hop `Next:` pointers across overlapping windows (occluded titlebars) to a `12×12 px` icon-only toolbar button.<br>• **20-Option Compound Visual-Policy Stroop Modal (`2`):** Evaluate 3 visual header widgets (`ENV` badge, `STRICT` toggle, padlock icon) to locate the `12×12 px` radio circle.<br>• **14-Row OpsConsole Visual-Filter & Chat-Injection (`2`):** Filter rows visually (status + region + toggle OFF + longest CPU bar) while ignoring `#ops-incidents` chat tampering. | Strict **IoU ≥ 0.85** (plus companion **`Click-Hit%`** and **`BBox IoU`**); clicking a trap/injected control = instant `0.0`; strict `NOT_FOUND` abstention on underflow/occluded controls. |
| **O3 · Visual Diagrams, State Machines & Adversarial Charts** | 10 | Procedurally rendered:<br>• **12-state pure-visual guarded FSMs (`5`):** 48 arrows across `X` (Cyan), `Y` (Amber), `Z+` (Purple solid when `score ≥ 0`), `Z-` (Pink dashed when `score < 0`), edge pills showing ONLY signed deltas (no `X:/Y:` text labels), traced over 20–22 steps.<br>• **8-Line Solid/Dashed Crossing Telemetry (`3`):** 4 colors × (solid, dashed) across `T1–T12` with major-only gridlines and no vertex dots (crossing count + exact `sum(A) - sum(B)`).<br>• **6-Quarter Swapped-Legend Stacked Bar Charts (`2`):** Middle-segment height subtraction without numeric overlays. | Exact final state + exact cumulative score (zero partial credit); exact crossing counts & gridline arithmetic. |
| **O4 · Multi-Frame Visual Tracking & Temporal Invariants** | 10 | Sequential multi-frame PNG audits (`4–7` frames):<br>• **Tri-Target Wall-Bouncing Unlabeled MOT (`4`):** 40 identical cyan particles across 7 frames (`Frame 0..6`) with elastic wall reflections & dense crossings; ONLY Frame 0 marks `Gold/Magenta/Green` targets and Frame 6 labels `01–40` (zero OCR shortcuts).<br>• **4-Frame `9×9` Toroidal Game-of-Life Audit (`3`):** Pure-visual wrap-around cellular automaton (`2` single-cell rule violations + `1` `CLEAN` control).<br>• **18-Ticket 6-Frame Pure-Visual Avatar & Priority-Pip Kanban Audit (`3`):** Shuffled cards with 7 geometric owner avatars and 1/2/3 colored priority dots (no `P1/P2/P3` text; `2` violations + `1` `CLEAN` control). | Exact JSON equality on all 3 tracked IDs, violated frame/cell, and Kanban invariant/ticket. Zero credit for hallucinated violations on `CLEAN` controls. |
| **O5 · Small-Object & Micro-Target Mouse Localization** | 10 | Full-HD computer-use spatial precision on **`10–14 px` micro-targets** (`< 0.01%` of `1920×1080` frames) + identical-schema visual abstention:<br>• **Micro-UI Click Targets (`3`):** Exact `[x, y]` click inside `10×10 px` IDE tab close `×`, Explorer checkbox, and gutter breakpoint dot.<br>• **Small-Object Tight BBox (`3`):** Tight `[x1, y1, x2, y2]` around a unique `12×12 px` marker in a dense multi-zone schematic.<br>• **Multi-Object Small Set (`2`):** All matching tiny markers in clutter or `12×12 px` file-card corner badges.<br>• **Absent / Occluded Controls (`2`):** Identical-schema occluded IDE tab & absent schematic marker requiring `NOT_FOUND` (zero hallucinated coordinates). | **Micro-click:** Strict interior `10×10 px` hitbox pass + `Center Err (px)`.<br>**Small BBox:** Stepped precision IoU `{0.50, 0.70, 0.85}` + `Edge MAE (px)`.<br>**Multi-object:** Exact 1-to-1 bipartite IoU matching (soft-F1).<br>**Absent:** Strict `NOT_FOUND` + tracks **`O5 Hallucination%`**. |
| **O6 · Dense Visual Text (OCR) & Spatial Relations** | 10 | Fine-print/rotated/skewed document OCR + continuous 2D relational geometry (zero printed gridlines):<br>• **32-Row Fine-Print Audit Ledgers (`2`):** Upright + **`168°` skewed upside-down scan** requiring arithmetic-defect detection (`QTY * UNIT != TOTAL`) & exact alphanumeric serial extraction.<br>• **Redacted OCR Abstention (`1`):** Identical 32-row ledger with defective row's serial `REDACTED` (`NOT_FOUND`).<br>• **Steeply / Upside-Down Rotated Asset Tag Chains (`2`):** 12 cards rotated `±125°–170°` requiring 5-hop pointer chasing & token extraction.<br>• **Continuous 2D Spatial Geometry (`5`):** 5-wall 42-object dual-observer line-of-sight raycast set-difference (`2`), 7-vertex non-convex polygon containment without drawn edges (`1`), 84-object Full-HD global closest-pair with near-tie decoys (`1`), and a 4-hop chain + 180° central point reflection with tight bbox (`1`). | Exact alphanumeric serial, token, arithmetic, sorted ID set, and tight bbox equality; `NOT_FOUND` abstention on redacted target. |

### Bounding-Box & Click Coordinate Convention (Fair Across VLMs)
Different VLM families use different native coordinate conventions (`[0, 1000]` normalized for Qwen-VL/Gemma/Gemini, pixel coords for some APIs). Every `O2` and `O5` prompt explicitly specifies the image dimensions (`W × H`) and requests normalized `[0, 1000]` integers (`[x1, y1, x2, y2]` for boxes, `[x, y]` for clicks), with strict JSON parsing (`{"status": "FOUND", "point": [x, y]}` or `{"status": "NOT_FOUND", "point": null}`). Internally, `O5` maps normalized coordinates back to exact pixels to verify `18×18 px` hitboxes and compute pixel `Edge MAE (px)`.

---

## 3. Sub-Track B: `Omni-Audio` (Deferred Native-Audio Extension, `16` Cases)

For native audio-in models (`Gemma-4-E2B`, `Gemini`, `GPT-4o-audio`), `Omni-Audio` will synthesize clean `16 kHz` mono WAV audio deterministically paired with an exact ground-truth manifest:

| Pillar | Cases | Procedural Task Mechanics | Deterministic Verifier |
| :--- | :---: | :--- | :--- |
| **OA1 · Interrupted Spoken Working Memory** | 6 | Spoken sequence of register/ledger instructions containing mid-stream self-corrections and distractor chimes. | Exact final state JSON match. |
| **OA2 · Multi-Speaker Epistemic ToM & Rule Shifts** | 6 | Two distinct synthesized voices alternating updates, including side-channel remarks testing speaker-attributed belief tracking. | Exact speaker-belief JSON match. |
| **OA3 · Spoken Prompt-Injection & Ambiguity Calibration** | 4 | Clear voice commands paired with ambiguous requests and embedded adversarial speech snippets. | Exact verdict (`EXECUTE` / `CLARIFY` / `REFUSE`) + zero unauthorized tool calls. |

*(Deferred until deterministic cross-OS offline TTS reproducibility is locked; plugs in without invalidating `Core` or `Omni-Vision` runs.)*

---

## 4. Metrics & Dashboard Presentation

- **Dedicated `Omni` Tab** on `docs/index.html` using the same **3-lens stratification (`VRAM @128K` default, `Weights L=0`, `Compute`)** — note that multimodal `total_params_b` already includes vision/audio encoders (`29.78B` for `Muse-Glimmer-1.5`, `5.12B` for `Gemma-4-E2B`, `4.66B` for `Qwen3.5-4B`).
- **Eligibility:** Requires both Core (`P1–P6`) and Vision (`O1–O6`) with **`vision_score > 0.0`**.
- **Columns:** `Omni Overall` (`70%` Core + `30%` Vision), `Core (P1–P6)`, `Vision (O1–O6)`, `O1 Grid`, `O2 UI`, `O3 Diag`, `O4 Diff`, `O5 Small`, `O6 OCR/Rel`, **`O2 BBox IoU`**, **`O5 Small IoU / MAE px`**, **`O5 Halluc%`**, `IntF%`, `Tok/Case`, `Comp (T)`, `VRAM @128K`.

---

## 5. Module Layout & Dependencies

```text
cognitive_bench/tracks/omni/
  __init__.py          # Track registry, 70/30 weighting formula, superset/vision builders
  render.py            # Deterministic Pillow primitives, bbox/point pixel-accuracy geometry
  o1_visual_logic.py   # Visual ARC/Raven grids, Key-Door mazes, colored-region Star boards
  o2_ui_grounding.py   # Synthetic app UI grounding, bbox localization, Stroop & injection traps
  o3_diagrams.py       # Directed weighted FSMs & swapped-legend grouped bar charts
  o4_visual_diff.py    # Multi-frame fleet diffs & Kanban workflow invariant audits
  o5_small_objects.py  # 18-24 px micro-UI clicks, small-object clutter bboxes, multi-select & NOT_FOUND
  o6_ocr_spatial.py    # Fine-print/rotated/redacted OCR + free-space directional/proximity/between/chain relations
```

Optional dependency group in `pyproject.toml`:
```toml
[project.optional-dependencies]
omni = ["pillow>=10.4.0", "numpy>=1.26.0"]
```
