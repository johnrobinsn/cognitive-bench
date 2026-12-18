"""Pillar 1: Fluid Logic, Core Math & Precision Calibration (28 procedural cases, v0.3.0-rfc).

Benchmark Canary: COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09

Subtasks:
- 1A. Procedural Zebra/CSP Logic Grids (6) + Tier-3 9x9 2-Star Battle & 6x6 Skyscraper+Killer-Cage Latin Square (2) = 8 cases
- 1B. Few-Shot Inductive Rule Discovery (3 1D + 2 Tier-3 2D Spatial ARC-2: Gravity+Halo+Rot & Legend-Driven Stencil+Gravity) + 2 Rewrite Automata + 1 Tier-3 5x5 Asymmetric Domineering = 8 cases
- 1C. Core Math (3) + Tier-3 Exact 2-Player Asymmetric Poison-Grid (Chomp) Strategic Game Theory (5x6, 6x6, 5x7) = 6 cases
- 1D. Precision / Calculator Calibration (6 interactive cases)
"""

from __future__ import annotations

from collections import deque
import fractions
import itertools
import json
import random
import re
from typing import Any

from cognitive_bench.parsing import extract_final_answer, extract_json_object, parse_number
from cognitive_bench.pillars.base import BenchTask
from cognitive_bench.types import InteractiveEnv, ModelTurn, ToolCall

PILLAR_ID = "p1_logic_math"
PILLAR_TITLE = "Fluid Logic, Core Math & Precision Calibration"


# ---------------------------------------------------------------------------
# 1A. Procedural Zebra/CSP Grids (6) + Tier-3 Skyscraper + Killer-Cage Latin Squares (2) = 8 cases
# ---------------------------------------------------------------------------
def _vis_count(seq: list[int] | tuple[int, ...]) -> int:
    mx = 0
    cnt = 0
    for x in seq:
        if x > mx:
            mx = x
            cnt += 1
    return cnt


def _build_skyscraper_csp_case(rng: random.Random, idx: int, n: int) -> BenchTask:
    """Generate a guaranteed-unique N×N Skyscraper + Killer-Cage (+ Inequality for 6×6) Latin Square."""
    base = [[(r + c) % n + 1 for c in range(n)] for r in range(n)]
    rng.shuffle(base)
    cols = list(range(n))
    rng.shuffle(cols)
    syms = list(range(1, n + 1))
    rng.shuffle(syms)
    grid = [[syms[base[r][c] - 1] for c in cols] for r in range(n)]

    top = [_vis_count([grid[r][c] for r in range(n)]) for c in range(n)]
    bot = [_vis_count([grid[r][c] for r in range(n - 1, -1, -1)]) for c in range(n)]
    left = [_vis_count(grid[r]) for r in range(n)]
    right = [_vis_count(grid[r][::-1]) for r in range(n)]

    all_perms = list(itertools.permutations(range(1, n + 1)))

    def _count_sols(
        cages: list[tuple[tuple[tuple[int, int], ...], int]],
        ineqs: list[tuple[int, int, int, int]],
        fixed: dict[tuple[int, int], int],
        limit: int = 2,
    ) -> int:
        row_cands: list[list[tuple[int, ...]]] = []
        for r in range(n):
            cs = []
            for p in all_perms:
                if _vis_count(p) != left[r] or _vis_count(p[::-1]) != right[r]:
                    continue
                ok = True
                for (fr, fc), fv in fixed.items():
                    if fr == r and p[fc] != fv:
                        ok = False
                        break
                if not ok:
                    continue
                for r1, c1, r2, c2 in ineqs:
                    if r1 == r and r2 == r and not (p[c1] < p[c2]):
                        ok = False
                        break
                if not ok:
                    continue
                for cells, target_s in cages:
                    if all(rr == r for rr, _ in cells):
                        if sum(p[cc] for _, cc in cells) != target_s:
                            ok = False
                            break
                if ok:
                    cs.append(p)
            if not cs:
                return 0
            row_cands.append(cs)

        cur_g: list[tuple[int, ...] | None] = [None] * n
        col_used = [0] * n
        sols = 0

        def _bt(r: int) -> None:
            nonlocal sols
            if r == n:
                for c in range(n):
                    col = [cur_g[rr][c] for rr in range(n)]  # type: ignore[index]
                    if _vis_count(col) != top[c] or _vis_count(col[::-1]) != bot[c]:
                        return
                sols += 1
                return
            for p in row_cands[r]:
                ok = True
                for c in range(n):
                    if col_used[c] & (1 << p[c]):
                        ok = False
                        break
                if not ok:
                    continue
                for r1, c1, r2, c2 in ineqs:
                    if r1 == r - 1 and r2 == r and not (cur_g[r - 1][c1] < p[c2]):  # type: ignore[index]
                        ok = False
                        break
                    if r1 == r and r2 == r - 1 and not (p[c1] < cur_g[r - 1][c2]):  # type: ignore[index]
                        ok = False
                        break
                if not ok:
                    continue
                for cells, target_s in cages:
                    if all(rr <= r for rr, _ in cells) and any(rr == r for rr, _ in cells) and not all(rr == r for rr, _ in cells):
                        s_v = sum((p[cc] if rr == r else cur_g[rr][cc]) for rr, cc in cells)  # type: ignore[index]
                        if s_v != target_s:
                            ok = False
                            break
                if not ok:
                    continue
                cur_g[r] = p
                for c in range(n):
                    col_used[c] |= 1 << p[c]
                _bt(r + 1)
                for c in range(n):
                    col_used[c] ^= 1 << p[c]
                if sols >= limit:
                    return

        _bt(0)
        return sols

    # Build clean non-overlapping 2-cell cages + adjacent inequalities until strictly unique (minimizing fixed givens!)
    cages: list[tuple[tuple[tuple[int, int], ...], int]] = []
    ineqs: list[tuple[int, int, int, int]] = []
    fixed: dict[tuple[int, int], int] = {}
    used_cells: set[tuple[int, int]] = set()

    # Candidate adjacent cell pairs (both horizontal & vertical)
    adj_pairs = []
    for r in range(n):
        for c in range(n):
            if c + 1 < n:
                adj_pairs.append(((r, c), (r, c + 1)))
            if r + 1 < n:
                adj_pairs.append(((r, c), (r + 1, c)))
    rng.shuffle(adj_pairs)

    target_cages = 4 if n == 5 else 6
    for p1, p2 in adj_pairs:
        if len(cages) >= target_cages:
            break
        if p1 not in used_cells and p2 not in used_cells:
            used_cells.add(p1)
            used_cells.add(p2)
            cages.append(((p1, p2), grid[p1[0]][p1[1]] + grid[p2[0]][p2[1]]))

    # Add inequalities if not yet unique
    rng.shuffle(adj_pairs)
    for (r1, c1), (r2, c2) in adj_pairs:
        if _count_sols(cages, ineqs, fixed) == 1:
            break
        if len(ineqs) >= (5 if n == 5 else 8):
            break
        if grid[r1][c1] < grid[r2][c2]:
            ineqs.append((r1, c1, r2, c2))
        else:
            ineqs.append((r2, c2, r1, c1))

    # Add minimal fixed givens ONLY if still > 1 solution
    all_cells = [(r, c) for r in range(n) for c in range(n)]
    rng.shuffle(all_cells)
    for r, c in all_cells:
        if _count_sols(cages, ineqs, fixed) == 1:
            break
        fixed[(r, c)] = grid[r][c]

    # Prune redundant fixed cells, then redundant inequalities, then redundant cages
    for k in list(fixed.keys()):
        v = fixed.pop(k)
        if _count_sols(cages, ineqs, fixed) != 1:
            fixed[k] = v
    i = 0
    while i < len(ineqs):
        trial = ineqs[:i] + ineqs[i + 1 :]
        if _count_sols(cages, trial, fixed) == 1:
            ineqs = trial
        else:
            i += 1
    assert _count_sols(cages, ineqs, fixed) == 1, f"Skyscraper {n}x{n} failed uniqueness!"

    cage_lines = "\n".join(
        f"  - R{c1[0]+1}C{c1[1]+1} + R{c2[0]+1}C{c2[1]+1} = {s}"
        for (c1, c2), s in cages
    )
    ineq_lines = (
        "\nInequality constraints:\n"
        + "\n".join(f"  - R{r1+1}C{c1+1} < R{r2+1}C{c2+1}" for r1, c1, r2, c2 in ineqs)
        if ineqs
        else ""
    )
    fixed_lines = (
        "\nPre-filled cells:\n"
        + "\n".join(f"  - R{r+1}C{c+1} = {v}" for (r, c), v in sorted(fixed.items()))
        if fixed
        else "\nPre-filled cells: NONE (0 given digits!)."
    )
    prompt = (
        f"TIER-3 SKYSCRAPER & KILLER-CAGE LATIN SQUARE ({n}×{n}, Guaranteed Unique Solution):\n"
        f"Fill an {n}×{n} grid (rows R1..R{n}, cols C1..C{n}) with integers 1..{n} so EVERY row and EVERY column contains each digit 1..{n} exactly once.\n"
        "Skyscraper Visibility Rule: Looking down a row or column from an edge, a cell of height `h` is visible iff strictly taller than every cell before it.\n"
        f"  - Top edge clues (C1..C{n}, looking top->bottom):    {top}\n"
        f"  - Bottom edge clues (C1..C{n}, looking bottom->top): {bot}\n"
        f"  - Left edge clues (R1..R{n}, looking left->right):   {left}\n"
        f"  - Right edge clues (R1..R{n}, looking right->left):  {right}\n\n"
        f"Killer-Cage sum constraints:\n{cage_lines}"
        f"{ineq_lines}{fixed_lines}\n\n"
        f"Return ONLY a JSON object with exact keys `\"R1\"`..`\"R{n}\"`, mapping each row to its list of {n} integers, e.g. "
        f'{{"R1": [1, ...], ..., "R{n}": [...]}}.'
    )
    expected_obj = {f"R{r + 1}": list(grid[r]) for r in range(n)}

    def _make_g(exp: dict[str, list[int]] = expected_obj):
        def _g(turn: ModelTurn):
            obj = extract_json_object(turn.content)
            if not isinstance(obj, dict):
                return 0.0, False, None, {"error": "no_json"}
            rows_ok = 0
            for rk, rv in exp.items():
                got_r = obj.get(rk) or obj.get(rk.lower())
                if isinstance(got_r, list) and len(got_r) == len(rv):
                    try:
                        if [int(x) for x in got_r] == rv:
                            rows_ok += 1
                    except Exception:
                        pass
            exact = rows_ok == len(exp)
            return (1.0 if exact else 0.0), exact, None, {"rows_ok": f"{rows_ok}/{len(exp)}"}

        return _g

    return BenchTask(
        case_id=f"p1_csp_{idx:02d}_sky{n}x{n}",
        pillar=PILLAR_ID,
        subtask="csp_logic",
        system_prompt="You are a rigorous formal constraint solver. Deduce the unique Latin square satisfying all visibility, cage-sum, and inequality constraints. Output valid JSON.",
        user_prompt=prompt,
        grade_single=_make_g(),
        oracle_single=lambda e=expected_obj: ModelTurn(content=json.dumps(e)),
        max_tokens=6144,
    )


def _build_starbattle_csp_case(rng: random.Random, idx: int) -> BenchTask:
    """Generate a guaranteed-unique 9x9 2-Star Battle pure spatial logic puzzle (0 arithmetic, <20ms!)."""
    n, stars_k = 9, 2
    row_pairs = [(c1, c2) for c1 in range(n) for c2 in range(c1 + 2, n)]

    def _find_stars() -> set[tuple[int, int]]:
        col_cnt = [0] * n
        placed: list[tuple[int, int]] = []

        def _bt(r: int) -> bool:
            if r == n:
                return True
            prev = set()
            if r > 0:
                for pc in placed[r - 1]:
                    prev.update((pc - 1, pc, pc + 1))
            cands = [
                (c1, c2) for c1, c2 in row_pairs
                if c1 not in prev and c2 not in prev and col_cnt[c1] < stars_k and col_cnt[c2] < stars_k
            ]
            rem = n - r - 1
            rng.shuffle(cands)
            for c1, c2 in cands:
                col_cnt[c1] += 1; col_cnt[c2] += 1
                if all(stars_k - col_cnt[c] <= (rem + (0 if c in (c1, c2) else 1)) // 2 for c in range(n)):
                    placed.append((c1, c2))
                    if _bt(r + 1):
                        return True
                    placed.pop()
                col_cnt[c1] -= 1; col_cnt[c2] -= 1
            return False

        assert _bt(0)
        return {(r, c) for r, (c1, c2) in enumerate(placed) for c in (c1, c2)}

    def _count_sols(reg: list[list[int]], limit: int = 2) -> int:
        after = [[0] * n for _ in range(n + 1)]
        for r in range(n - 1, -1, -1):
            for k in range(n):
                after[r][k] = after[r + 1][k]
            for c in range(n):
                after[r][reg[r][c]] += 1
        col_cnt = [0] * n
        reg_cnt = [0] * n
        sols = 0

        def _bt(r: int, pmask: int) -> None:
            nonlocal sols
            if r == n:
                sols += 1
                return
            rem = n - r - 1
            for c1, c2 in row_pairs:
                if pmask & ((1 << c1) | (1 << c2)):
                    continue
                if col_cnt[c1] >= stars_k or col_cnt[c2] >= stars_k:
                    continue
                g1, g2 = reg[r][c1], reg[r][c2]
                if (g1 == g2 and reg_cnt[g1] + 2 > stars_k) or (g1 != g2 and (reg_cnt[g1] >= stars_k or reg_cnt[g2] >= stars_k)):
                    continue
                col_cnt[c1] += 1; col_cnt[c2] += 1; reg_cnt[g1] += 1; reg_cnt[g2] += 1
                ok = True
                for c in range(n):
                    need = stars_k - col_cnt[c]
                    if need > 0 and need > (rem + (0 if c in (c1, c2) else 1)) // 2:
                        ok = False; break
                if ok:
                    for k in range(n):
                        if stars_k - reg_cnt[k] > after[r + 1][k]:
                            ok = False; break
                if ok:
                    nm = 0
                    for cc in (c1, c2):
                        for dc in (-1, 0, 1):
                            if 0 <= cc + dc < n:
                                nm |= 1 << (cc + dc)
                    _bt(r + 1, nm)
                    if sols >= limit:
                        col_cnt[c1] -= 1; col_cnt[c2] -= 1; reg_cnt[g1] -= 1; reg_cnt[g2] -= 1
                        return
                col_cnt[c1] -= 1; col_cnt[c2] -= 1; reg_cnt[g1] -= 1; reg_cnt[g2] -= 1

        _bt(0, 0)
        return sols

    for _ in range(400):
        stars = _find_stars()
        sl = sorted(stars); rng.shuffle(sl)
        reg = [[-1] * n for _ in range(n)]
        pairs = []
        while sl:
            s1 = sl.pop(0)
            sl.sort(key=lambda s: abs(s[0] - s1[0]) + abs(s[1] - s1[1]))
            s2 = sl.pop(rng.randint(0, min(2, len(sl) - 1)))
            pairs.append((s1, s2))
        for k, (s1, s2) in enumerate(pairs):
            reg[s1[0]][s1[1]] = k; reg[s2[0]][s2[1]] = k
        ok = True
        for k, (s1, s2) in enumerate(pairs):
            q = deque([s1]); par: dict[tuple[int, int], tuple[int, int] | None] = {s1: None}; hit = False
            while q:
                u = q.popleft()
                if u == s2:
                    hit = True; break
                r, c = u
                nbrs = [(r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)]
                rng.shuffle(nbrs)
                for nr, nc in nbrs:
                    if 0 <= nr < n and 0 <= nc < n and (nr, nc) not in par and reg[nr][nc] in (-1, k):
                        par[(nr, nc)] = u; q.append((nr, nc))
            if not hit:
                ok = False; break
            cur: tuple[int, int] | None = s2
            while cur is not None:
                reg[cur[0]][cur[1]] = k; cur = par[cur]
        if not ok:
            continue
        un = {(r, c) for r in range(n) for c in range(n) if reg[r][c] == -1}
        while un:
            fr = []
            for r, c in un:
                adj = {reg[r + dr][c + dc] for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
                       if 0 <= r + dr < n and 0 <= c + dc < n and reg[r + dr][c + dc] != -1}
                if adj:
                    fr.append((r, c, list(adj)))
            if not fr:
                ok = False; break
            r, c, adj = rng.choice(fr)
            reg[r][c] = rng.choice(adj); un.remove((r, c))
        if not ok:
            continue
        if min(sum(1 for r in range(n) for c in range(n) if reg[r][c] == k) for k in range(n)) < 4:
            continue
        if _count_sols(reg, 2) == 1:
            letters = "ABCDEFGHI"
            grid_txt = "\n".join(f"R{r+1}: " + " ".join(letters[reg[r][c]] for c in range(n)) for r in range(n))
            exp = {f"R{r+1}": sorted([c + 1 for rr, c in stars if rr == r]) for r in range(n)}
            prompt = (
                "TIER-3 PURE SPATIAL LOGIC — 9×9 TWO-STAR BATTLE (Guaranteed Unique Solution):\n"
                "Below is a 9×9 grid (rows R1..R9, columns 1..9) partitioned into 9 irregular contiguous regions labeled A..I:\n\n"
                f"{grid_txt}\n\n"
                "Rules:\n"
                "1. Place EXACTLY 2 stars in every row (R1..R9).\n"
                "2. Place EXACTLY 2 stars in every column (1..9).\n"
                "3. Place EXACTLY 2 stars in every lettered region (A..I).\n"
                "4. NO two stars may touch horizontally, vertically, OR diagonally (8-neighbor exclusion).\n\n"
                'Return ONLY a JSON object mapping `"R1"`..`"R9"` to the sorted 1-indexed column pair `[c1, c2]` of the two stars in each row, e.g. `{"R1": [2, 7], ...}`.'
            )

            def _make_sb_g(e: dict[str, list[int]] = exp):
                def _g(turn: ModelTurn):
                    obj = extract_json_object(turn.content)
                    if not isinstance(obj, dict):
                        return 0.0, False, None, {"error": "no_json"}
                    ok_r = 0
                    for rk, rv in e.items():
                        gv = obj.get(rk) or obj.get(rk.lower())
                        if isinstance(gv, list) and len(gv) == 2:
                            try:
                                if sorted(int(x) for x in gv) == rv:
                                    ok_r += 1
                            except Exception:
                                pass
                    exact = ok_r == 9
                    return (1.0 if exact else 0.0), exact, None, {"rows_ok": f"{ok_r}/9"}
                return _g

            return BenchTask(
                case_id=f"p1_csp_{idx:02d}_starbattle9x9",
                pillar=PILLAR_ID,
                subtask="csp_logic",
                system_prompt="You are a rigorous formal spatial logician. Deduce the unique 9x9 2-Star Battle solution and output valid JSON.",
                user_prompt=prompt,
                grade_single=_make_sb_g(),
                oracle_single=lambda e=exp: ModelTurn(content=json.dumps(e)),
                max_tokens=8192,
            )
    raise RuntimeError("StarBattle 9x9 uniqueness search exhausted")


def _build_csp_cases(rng: random.Random) -> list[BenchTask]:
    names_pool = ["Aria", "Bram", "Cora", "Dax", "Elin", "Finn", "Gale", "Hana"]
    roles_pool = ["Pilot", "Medic", "Coder", "Scout", "Chef", "Scribe"]
    colors_pool = ["Amber", "Cobalt", "Jade", "Ochre", "Slate", "Ruby"]
    items_pool = ["Compass", "Lantern", "Keycard", "Scanner", "Satchel", "Beacon"]
    cases: list[BenchTask] = []

    configs = [
        (3, False, False, False),
        (4, False, False, False),
        (4, True, False, False),
        (4, True, False, False),
        (5, False, False, False),
        (5, True, True, True),  # Tier-3: 5x4 indirect CSP
    ]
    for idx, (n, with_color, with_item, tier3) in enumerate(configs, 1):
        people = rng.sample(names_pool, n)
        roles = rng.sample(roles_pool, n)
        colors = rng.sample(colors_pool, n) if with_color else []
        items = rng.sample(items_pool, n) if with_item else []

        perm_p, perm_r, perm_c, perm_i = list(people), list(roles), list(colors), list(items)
        rng.shuffle(perm_p); rng.shuffle(perm_r)
        if with_color: rng.shuffle(perm_c)
        if with_item: rng.shuffle(perm_i)

        candidate_clues: list[tuple[str, Any]] = []
        for i in range(n):
            p, r = perm_p[i], perm_r[i]
            candidate_clues.append((f"{p} is the {r}.", ("eq_pr", p, r)))
            if i == 0:
                candidate_clues.append((f"{p} is in slot 1.", ("pos_p", p, 1)))
                candidate_clues.append((f"The {r} is in slot 1.", ("pos_r", r, 1)))
            if i == n - 1:
                candidate_clues.append((f"{p} is in slot {n}.", ("pos_p", p, n)))
                candidate_clues.append((f"The {r} is in slot {n}.", ("pos_r", r, n)))
            if i + 1 < n:
                p2, r2 = perm_p[i + 1], perm_r[i + 1]
                if not tier3:
                    candidate_clues.append((f"{p} is immediately to the left of {p2} (slot({p}) + 1 = slot({p2})).", ("adj_pp", p, p2)))
                    candidate_clues.append((f"The {r} is immediately to the left of {p2}.", ("adj_rp", r, p2)))
                    candidate_clues.append((f"{p} is immediately to the left of the {r2}.", ("adj_pr", p, r2)))
                    candidate_clues.append((f"The {r} is immediately to the left of the {r2}.", ("adj_rr", r, r2)))
                else:
                    candidate_clues.append((f"{p} and {p2} are in adjacent slots (|slot({p}) - slot({p2})| = 1).", ("uadj_pp", p, p2)))
                    candidate_clues.append((f"The {r} and {p2} are in adjacent slots (in either order).", ("uadj_rp", r, p2)))
                    candidate_clues.append((f"The {r} and the {r2} are in adjacent slots (in either order).", ("uadj_rr", r, r2)))
            if tier3 and i + 2 < n:
                p3 = perm_p[i + 2]
                candidate_clues.append((f"There is exactly 1 slot between {p} and {p3} (|slot({p}) - slot({p3})| = 2, either order).", ("udist2_pp", p, p3)))
                candidate_clues.append((f"There is exactly 1 slot between the {r} and {p3} (|slot({r}) - slot({p3})| = 2, either order).", ("udist2_rp", r, p3)))
                candidate_clues.append((f"slot({p}) + slot({p3}) = {(i + 1) + (i + 3)}.", ("sum_pp", p, p3, (i + 1) + (i + 3))))
                candidate_clues.append((f"{perm_p[i + 1]} sits somewhere strictly between {p} and {p3} (either order).", ("betw_ppp", perm_p[i + 1], p, p3)))
            for j in range(i + 1, n):
                candidate_clues.append((f"{perm_p[i]} is somewhere to the left of {perm_p[j]}.", ("lt_pp", perm_p[i], perm_p[j])))
                if tier3 and j >= i + 2:
                    candidate_clues.append((f"{perm_p[i]} and {perm_p[j]} are NOT in adjacent slots.", ("notadj_pp", perm_p[i], perm_p[j])))
                if tier3 and ((i + 1) % 2 != (j + 1) % 2):
                    candidate_clues.append((f"slot({perm_p[i]}) and slot({perm_p[j]}) have OPPOSITE parity (one odd, one even).", ("opppar_pp", perm_p[i], perm_p[j])))
            wrong_r = roles[(roles.index(r) + 1) % n]
            candidate_clues.append((f"{p} is NOT the {wrong_r}.", ("neq_pr", p, wrong_r)))
            if with_color:
                c = perm_c[i]
                candidate_clues.append((f"{p} wears {c}.", ("eq_pc", p, c)))
                candidate_clues.append((f"The {r} wears {c}.", ("eq_rc", r, c)))
                if tier3:
                    wrong_c = colors[(colors.index(c) + 1) % n]
                    candidate_clues.append((f"{p} does NOT wear {wrong_c}.", ("neq_pc", p, wrong_c)))
                    if i + 1 < n:
                        candidate_clues.append((f"The person wearing {c} is adjacent to {perm_p[i+1]} (either side).", ("uadj_cp", c, perm_p[i + 1])))
                        candidate_clues.append((f"The person wearing {c} is adjacent to the {perm_r[i+1]} (either side).", ("uadj_cr", c, perm_r[i + 1])))
                        candidate_clues.append((f"The person wearing {c} is adjacent to the person wearing {perm_c[i+1]} (either side).", ("uadj_cc", c, perm_c[i + 1])))
                    if i + 2 < n:
                        candidate_clues.append((f"|slot({c}) - slot({perm_p[i+2]})| = 2 (either order).", ("udist2_cp", c, perm_p[i + 2])))
                elif i + 1 < n:
                    candidate_clues.append((f"The person wearing {c} is immediately to the left of {perm_p[i+1]}.", ("adj_cp", c, perm_p[i + 1])))
                    candidate_clues.append((f"The person wearing {c} is immediately to the left of the {perm_r[i+1]}.", ("adj_cr", c, perm_r[i + 1])))
            if with_item:
                it = perm_i[i]
                candidate_clues.append((f"{p} carries the {it}.", ("eq_pi", p, it)))
                candidate_clues.append((f"The {r} carries the {it}.", ("eq_ri", r, it)))
                if with_color:
                    candidate_clues.append((f"The person wearing {perm_c[i]} carries the {it}.", ("eq_ci", perm_c[i], it)))
                wrong_it = items[(items.index(it) + 1) % n]
                candidate_clues.append((f"The {r} does NOT carry the {wrong_it}.", ("neq_ri", r, wrong_it)))
                if i + 1 < n:
                    candidate_clues.append((f"The person carrying the {it} is adjacent to {perm_p[i+1]} (either side).", ("uadj_ip", it, perm_p[i + 1])))
                    candidate_clues.append((f"The person carrying the {it} is adjacent to the {perm_r[i+1]} (either side).", ("uadj_ir", it, perm_r[i + 1])))
                    if with_color:
                        candidate_clues.append((f"The person carrying the {it} is adjacent to the person wearing {perm_c[i+1]} (either side).", ("uadj_ic", it, perm_c[i + 1])))
                    candidate_clues.append((f"The person carrying the {it} is adjacent to the person carrying the {perm_i[i+1]} (either side).", ("uadj_ii", it, perm_i[i + 1])))
                if i + 2 < n:
                    candidate_clues.append((f"|slot({it}) - slot({perm_r[i+2]})| = 2 (either order).", ("udist2_ir", it, perm_r[i + 2])))

        rng.shuffle(candidate_clues)

        def _count_solutions(clues: list[tuple[str, Any]], limit: int = 2) -> int:
            p_clues = [t for _, t in clues if t[0] in ("pos_p", "adj_pp", "uadj_pp", "udist2_pp", "sum_pp", "betw_ppp", "lt_pp", "notadj_pp", "opppar_pp")]
            r_only = [t for _, t in clues if t[0] in ("pos_r", "adj_rr", "uadj_rr")]
            pr_clues = [t for _, t in clues if t[0] in ("eq_pr", "neq_pr", "adj_rp", "adj_pr", "uadj_rp", "udist2_rp")]
            c_only = [t for _, t in clues if t[0] in ("uadj_cc",)]
            c_p_clues = [t for _, t in clues if t[0] in ("eq_pc", "neq_pc", "adj_cp", "uadj_cp", "udist2_cp")]
            c_r_clues = [t for _, t in clues if t[0] in ("eq_rc", "adj_cr", "uadj_cr")]
            i_only = [t for _, t in clues if t[0] in ("uadj_ii",)]
            i_pr_clues = [t for _, t in clues if t[0] in ("eq_pi", "eq_ri", "neq_ri", "uadj_ip", "uadj_ir", "udist2_ir")]
            i_c_clues = [t for _, t in clues if t[0] in ("eq_ci", "uadj_ic")]
            if with_color and not (c_only or c_p_clues or c_r_clues): return limit
            if with_item and not (i_only or i_pr_clues or i_c_clues): return limit

            valid_p = []
            for pp in itertools.permutations(people):
                mp = {x: k + 1 for k, x in enumerate(pp)}
                ok = True
                for tag in p_clues:
                    k = tag[0]
                    if k == "pos_p" and mp[tag[1]] != tag[2]: ok = False; break
                    if k == "adj_pp" and mp[tag[1]] + 1 != mp[tag[2]]: ok = False; break
                    if k == "uadj_pp" and abs(mp[tag[1]] - mp[tag[2]]) != 1: ok = False; break
                    if k == "udist2_pp" and abs(mp[tag[1]] - mp[tag[2]]) != 2: ok = False; break
                    if k == "sum_pp" and mp[tag[1]] + mp[tag[2]] != tag[3]: ok = False; break
                    if k == "betw_ppp":
                        a, b, c = mp[tag[1]], mp[tag[2]], mp[tag[3]]
                        if not ((b < a < c) or (c < a < b)): ok = False; break
                    if k == "lt_pp" and not (mp[tag[1]] < mp[tag[2]]): ok = False; break
                    if k == "notadj_pp" and abs(mp[tag[1]] - mp[tag[2]]) == 1: ok = False; break
                    if k == "opppar_pp" and (mp[tag[1]] % 2 == mp[tag[2]] % 2): ok = False; break
                if ok: valid_p.append(mp)
            if not valid_p: return 0

            valid_r = []
            for pr in itertools.permutations(roles):
                mr = {x: k + 1 for k, x in enumerate(pr)}
                ok = True
                for tag in r_only:
                    k = tag[0]
                    if k == "pos_r" and mr[tag[1]] != tag[2]: ok = False; break
                    if k == "adj_rr" and mr[tag[1]] + 1 != mr[tag[2]]: ok = False; break
                    if k == "uadj_rr" and abs(mr[tag[1]] - mr[tag[2]]) != 1: ok = False; break
                if ok: valid_r.append(mr)
            if not valid_r: return 0

            valid_c = []
            if with_color:
                for pc in itertools.permutations(colors):
                    mc = {x: k + 1 for k, x in enumerate(pc)}
                    if all(abs(mc[tag[1]] - mc[tag[2]]) == 1 for tag in c_only): valid_c.append(mc)
                if not valid_c: return 0

            valid_i = []
            if with_item:
                for pi in itertools.permutations(items):
                    mi = {x: k + 1 for k, x in enumerate(pi)}
                    if all(abs(mi[tag[1]] - mi[tag[2]]) == 1 for tag in i_only): valid_i.append(mi)
                if not valid_i: return 0

            if not pr_clues and not with_color and not with_item and len(valid_p) * len(valid_r) >= limit: return limit
            count = 0
            for mp in valid_p:
                if with_color:
                    cand_c_p = []
                    for mc in valid_c:
                        ok_cp = True
                        for tag in c_p_clues:
                            k = tag[0]
                            if k == "eq_pc" and mp[tag[1]] != mc[tag[2]]: ok_cp = False; break
                            if k == "neq_pc" and mp[tag[1]] == mc[tag[2]]: ok_cp = False; break
                            if k == "adj_cp" and mc[tag[1]] + 1 != mp[tag[2]]: ok_cp = False; break
                            if k == "uadj_cp" and abs(mc[tag[1]] - mp[tag[2]]) != 1: ok_cp = False; break
                            if k == "udist2_cp" and abs(mc[tag[1]] - mp[tag[2]]) != 2: ok_cp = False; break
                        if ok_cp: cand_c_p.append(mc)
                    if not cand_c_p: continue
                else:
                    cand_c_p = [None]  # type: ignore[list-item]
                for mr in valid_r:
                    ok_r = True
                    for tag in pr_clues:
                        k = tag[0]
                        if k == "eq_pr" and mp[tag[1]] != mr[tag[2]]: ok_r = False; break
                        if k == "neq_pr" and mp[tag[1]] == mr[tag[2]]: ok_r = False; break
                        if k == "adj_rp" and mr[tag[1]] + 1 != mp[tag[2]]: ok_r = False; break
                        if k == "adj_pr" and mp[tag[1]] + 1 != mr[tag[2]]: ok_r = False; break
                        if k == "uadj_rp" and abs(mr[tag[1]] - mp[tag[2]]) != 1: ok_r = False; break
                        if k == "udist2_rp" and abs(mr[tag[1]] - mp[tag[2]]) != 2: ok_r = False; break
                    if not ok_r: continue
                    if not with_color:
                        count += 1
                        if count >= limit: return count
                        continue
                    cand_i_pr = []
                    if with_item:
                        for mi in valid_i:
                            ok_ipr = True
                            for tag in i_pr_clues:
                                k = tag[0]
                                if k == "eq_pi" and mp[tag[1]] != mi[tag[2]]: ok_ipr = False; break
                                if k == "eq_ri" and mr[tag[1]] != mi[tag[2]]: ok_ipr = False; break
                                if k == "neq_ri" and mr[tag[1]] == mi[tag[2]]: ok_ipr = False; break
                                if k == "uadj_ip" and abs(mi[tag[1]] - mp[tag[2]]) != 1: ok_ipr = False; break
                                if k == "uadj_ir" and abs(mi[tag[1]] - mr[tag[2]]) != 1: ok_ipr = False; break
                                if k == "udist2_ir" and abs(mi[tag[1]] - mr[tag[2]]) != 2: ok_ipr = False; break
                            if ok_ipr: cand_i_pr.append(mi)
                        if not cand_i_pr: continue
                    for mc in cand_c_p:
                        ok_c = True
                        for tag in c_r_clues:
                            k = tag[0]
                            if k == "eq_rc" and mr[tag[1]] != mc[tag[2]]: ok_c = False; break
                            if k == "adj_cr" and mc[tag[1]] + 1 != mr[tag[2]]: ok_c = False; break
                            if k == "uadj_cr" and abs(mc[tag[1]] - mr[tag[2]]) != 1: ok_c = False; break
                        if not ok_c: continue
                        if not with_item:
                            count += 1
                            if count >= limit: return count
                        else:
                            for mi in cand_i_pr:
                                ok_ic = True
                                for tag in i_c_clues:
                                    k = tag[0]
                                    if k == "eq_ci" and mc[tag[1]] != mi[tag[2]]: ok_ic = False; break
                                    if k == "uadj_ic" and abs(mi[tag[1]] - mc[tag[2]]) != 1: ok_ic = False; break
                                if ok_ic:
                                    count += 1
                                    if count >= limit: return count
            return count

        hard_tags = {
            "uadj_pp", "uadj_rp", "uadj_rr", "uadj_cp", "uadj_cr", "uadj_cc",
            "uadj_ip", "uadj_ir", "uadj_ic", "uadj_ii",
            "udist2_pp", "udist2_rp", "udist2_cp", "udist2_ir",
            "sum_pp", "betw_ppp", "opppar_pp", "notadj_pp", "neq_pr", "neq_pc", "neq_ri",
            "adj_rp", "adj_pr", "adj_rr", "adj_cp", "adj_cr", "lt_pp", "eq_rc", "eq_ci", "eq_ri",
        }
        chosen: list[tuple[str, Any]] = []
        candidate_clues.sort(key=lambda x: (0 if x[1][0] in hard_tags else 1))
        for cl in candidate_clues:
            chosen.append(cl)
            if _count_solutions(chosen) == 1:
                break
        chosen.sort(key=lambda x: (0 if x[1][0] not in hard_tags else 1))
        i_pr = 0
        while i_pr < len(chosen):
            trial = chosen[:i_pr] + chosen[i_pr + 1 :]
            if trial and _count_solutions(trial) == 1:
                chosen = trial
            else:
                i_pr += 1
        rng.shuffle(chosen)

        expected_map = {
            str(i + 1): {
                "person": perm_p[i], "role": perm_r[i],
                **({"color": perm_c[i]} if with_color else {}),
                **({"item": perm_i[i]} if with_item else {}),
            }
            for i in range(n)
        }
        clue_lines = "\n".join(f"- {c[0]}" for c in chosen)
        col_line = f"\nColors: {', '.join(colors)}" if with_color else ""
        item_line = f"\nItems: {', '.join(items)}" if with_item else ""
        schema_ex = '{"1": {"person": "...", "role": "..."' + (', "color": "..."' if with_color else "") + (', "item": "..."' if with_item else "") + '}, ...}'
        prompt = (
            f"Solve this {n}-slot logic grid puzzle (slots numbered 1 to {n} from left to right).\n"
            f"People: {', '.join(people)}\nRoles: {', '.join(roles)}{col_line}{item_line}\n\n"
            f"Clues:\n{clue_lines}\n\n"
            f"Return ONLY a JSON object mapping slot number strings \"1\"..\"{n}\" to their exact attributes: {schema_ex}"
        )

        def _make_grader(exp: dict[str, dict[str, str]]):
            def _grade(turn: ModelTurn):
                obj = extract_json_object(turn.content) or {}
                slots_ok = 0
                for k, v_exp in exp.items():
                    got = obj.get(k) or obj.get(int(k)) if isinstance(obj, dict) else None
                    if isinstance(got, dict) and all(str(got.get(fk, "")).strip().lower() == fv.lower() for fk, fv in v_exp.items()):
                        slots_ok += 1
                exact = slots_ok == len(exp)
                return (1.0 if exact else 0.0), exact, None, {"slots_ok": f"{slots_ok}/{len(exp)}"}
            return _grade

        sfx = ("_c" if with_color else "") + ("_i" if with_item else "")
        cases.append(BenchTask(case_id=f"p1_csp_{idx:02d}_n{n}{sfx}", pillar=PILLAR_ID, subtask="csp_logic", system_prompt="You are a rigorous formal logician. Deduce the unique assignment and output valid JSON.", user_prompt=prompt, grade_single=_make_grader(expected_map), oracle_single=lambda exp=expected_map: ModelTurn(content=json.dumps(exp)), max_tokens=4096))

    # Cases 7 & 8: Tier-3 9x9 2-Star Battle + 6x6 Skyscraper+Killer-Cage Latin Square!
    cases.append(_build_starbattle_csp_case(rng, 7))
    cases.append(_build_skyscraper_csp_case(rng, 8, 6))
    return cases


# ---------------------------------------------------------------------------
# 1B. Few-Shot Inductive Rule Discovery (5: 3 1D + 2 Tier-3 2D Spatial ARC) + 3 Rewrite Automata = 8 cases
# ---------------------------------------------------------------------------
def _rot90_cw(g: list[list[int]]) -> list[list[int]]:
    n = len(g)
    return [[g[n - 1 - r][c] for r in range(n)] for c in range(n)]


def _rot90_ccw(g: list[list[int]]) -> list[list[int]]:
    n = len(g)
    return [[g[r][n - 1 - c] for r in range(n)] for c in range(n)]


def _trace_ray_bounce(grid: list[list[int]], c0: int, c1: int, c2: int, m_slash: int, m_bslash: int, wall: int) -> list[list[int]]:
    r"""Trace laser starting from source `c0` in direction of adjacent pointer `3`, reflecting 90° off `/` (`m_slash`) & `\` (`m_bslash`).
    Beam paints empty (0) cells with color c0 (0 bounces), c1 (1 bounce), c2 (2+ bounces); stops at boundary, wall, or cycle."""
    n = len(grid)
    out = [list(r) for r in grid]
    src = None
    ptr = None
    for r in range(n):
        for c in range(n):
            if grid[r][c] == c0:
                src = (r, c)
            elif grid[r][c] == 3:
                ptr = (r, c)
    assert src is not None and ptr is not None
    dr, dc = ptr[0] - src[0], ptr[1] - src[1]
    r, c = ptr[0] + dr, ptr[1] + dc
    bounces = 0
    seen: set[tuple[int, int, int, int]] = set()
    while 0 <= r < n and 0 <= c < n:
        if (r, c, dr, dc) in seen:
            break
        seen.add((r, c, dr, dc))
        cell = grid[r][c]
        if cell == wall or cell == c0 or cell == 3:
            break
        if cell == m_slash:
            # `/` mirror: (0,1)->(-1,0), (-1,0)->(0,1), (0,-1)->(1,0), (1,0)->(0,-1) => (-dc, -dr)
            dr, dc = -dc, -dr
            bounces += 1
        elif cell == m_bslash:
            # `\` mirror: (0,1)->(1,0), (1,0)->(0,1), (0,-1)->(-1,0), (-1,0)->(0,-1) => (dc, dr)
            dr, dc = dc, dr
            bounces += 1
        elif cell == 0:
            out[r][c] = c0 if bounces == 0 else (c1 if bounces == 1 else c2)
        r += dr
        c += dc
    return out


def _build_counterfactual_cases(rng: random.Random) -> list[BenchTask]:
    cases: list[BenchTask] = []

    # Rule 1: Partition evens (sorted asc, +c1) then odds (sorted desc, *2)
    c1 = rng.choice([1, 3, 5])
    def _r1(xs: list[int], off: int = c1) -> list[int]:
        return sorted([x + off for x in xs if x % 2 == 0]) + sorted([x * 2 for x in xs if x % 2 != 0], reverse=True)
    r1_train = [[4, 7, 2, 9, 6, 3], [10, 1, 8, 5, 2, 11], [6, 3, 12, 7, 4, 5], [8, 13, 2, 3, 10, 9]]
    r1_test1 = [2 * rng.randint(1, 7), 2 * rng.randint(1, 7) + 1] + [rng.randint(1, 15) for _ in range(4)]
    r1_test2 = [2 * rng.randint(1, 8), 2 * rng.randint(1, 8) + 1] + [rng.randint(2, 18) for _ in range(5)]

    # Rule 2: Deduplicate keeping LAST occurrence, then rotate RIGHT by r_rot
    r_rot = rng.choice([1, 2])
    def _r2(xs: list[int], rot: int = r_rot) -> list[int]:
        seen: set[int] = set(); kept_rev: list[int] = []
        for v in reversed(xs):
            if v not in seen: seen.add(v); kept_rev.append(v)
        dedup = list(reversed(kept_rev))
        k = rot % max(1, len(dedup))
        return dedup[-k:] + dedup[:-k] if k else dedup
    r2_train = [[1, 2, 3, 4, 5], [7, 2, 7, 4, 9, 2], [5, 8, 3, 5, 1, 8, 6], [4, 4, 9, 2, 9, 7]]
    r2_t1, r2_t2 = [rng.randint(1, 6) for _ in range(7)], [rng.randint(1, 7) for _ in range(8)]

    # Rule 3: Filter odd/negative, sum per key, sort by (-total, key)
    drop_odd = rng.choice([True, False])
    def _r3(pairs: list[list[Any]], odd_drop: bool = drop_odd) -> list[list[Any]]:
        totals: dict[str, int] = {}
        for k, v in pairs:
            if (odd_drop and v % 2 != 0) or ((not odd_drop) and v < 0): continue
            totals[k] = totals.get(k, 0) + v
        return [[k, v] for k, v in sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))]
    if drop_odd:
        r3_train = [[["A", 4], ["B", 8], ["A", 2], ["C", 10]], [["X", 5], ["Y", 6], ["X", 4], ["Z", 3], ["Y", 2]], [["M", 7], ["N", 2], ["M", 9], ["P", 8], ["N", 6]], [["K", 4], ["L", 1], ["K", 6], ["L", 4], ["J", 8]]]
        r3_t1 = [["A", rng.randint(1, 9)], ["B", 2 * rng.randint(1, 5)], ["A", 2 * rng.randint(1, 5)], ["C", 2 * rng.randint(1, 4) + 1], ["B", 2 * rng.randint(1, 4) + 1], ["D", 2 * rng.randint(2, 6)]]
        r3_t2 = [["P", 2 * rng.randint(1, 5) + 1], ["Q", 2 * rng.randint(2, 6)], ["R", 2 * rng.randint(1, 5)], ["Q", 2 * rng.randint(1, 4) + 1], ["P", 2 * rng.randint(2, 5)], ["R", 2 * rng.randint(1, 4)]]
    else:
        r3_train = [[["A", 4], ["B", 8], ["A", 3], ["C", 10]], [["X", -5], ["Y", 6], ["X", 4], ["Z", -3], ["Y", 5]], [["M", -7], ["N", 2], ["M", -2], ["P", 9], ["N", 6]], [["K", 4], ["L", -1], ["K", 7], ["L", 4], ["J", 8]]]
        r3_t1 = [["A", -rng.randint(2, 8)], ["B", rng.randint(2, 9)], ["A", rng.randint(3, 9)], ["C", -rng.randint(1, 6)], ["B", rng.randint(1, 7)], ["D", rng.randint(4, 11)]]
        r3_t2 = [["P", -rng.randint(1, 5)], ["Q", rng.randint(3, 10)], ["R", rng.randint(2, 8)], ["Q", -rng.randint(2, 6)], ["P", rng.randint(4, 9)], ["R", rng.randint(1, 6)]]

    # Rule 4 (Tier-3 2D Spatial ARC — 6x6 Gravity-to-Wall + Orthogonal Neighbor Halo + 90° Rotation!):
    # Non-zero non-wall (1..4) cells fall DOWN until stopped by bottom or wall `5` (walls stay fixed!);
    # then every 0 with >=2 orthogonal non-zero non-wall neighbors becomes `halo_c` (8 or 9); then rotate 90° CW/CCW!
    halo_c = rng.choice([8, 9])
    rot4_cw = rng.choice([True, False])
    def _r4(grid: list[list[int]], hc: int = halo_c, rcw: bool = rot4_cw) -> list[list[int]]:
        n = len(grid)
        g = [[0] * n for _ in range(n)]
        # Gravity column-by-column respecting stationary walls `5`
        for c in range(n):
            seg_bot = n - 1
            for r in range(n - 1, -1, -1):
                if grid[r][c] == 5:
                    g[r][c] = 5
                    seg_bot = r - 1
                elif grid[r][c] != 0:
                    g[seg_bot][c] = grid[r][c]
                    seg_bot -= 1
        out = [list(row) for row in g]
        for r in range(n):
            for c in range(n):
                if g[r][c] == 0:
                    nbrs = sum(
                        1 for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                        if 0 <= r + dr < n and 0 <= c + dc < n and g[r + dr][c + dc] in (1, 2, 3, 4)
                    )
                    if nbrs >= 2:
                        out[r][c] = hc
        return _rot90_cw(out) if rcw else _rot90_ccw(out)

    r4_train = [
        # 1. Pure gravity + rotation (no wall, no halo)
        [[0, 2, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 4, 0], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
        # 2. Wall `5` stops falling blocks above it (and walls do NOT count toward >=2 halo!)
        [[0, 1, 0, 0, 0, 0], [0, 0, 0, 3, 0, 0], [0, 0, 0, 0, 0, 0], [0, 5, 0, 0, 5, 0], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
        # 3. Shows >=2 non-wall orthogonal neighbor halo fill cleanly
        [[2, 0, 3, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 0, 0, 4, 0, 2], [0, 0, 0, 0, 0, 0]],
        # 4. Stacked blocks above & below walls + halo between adjacent columns
        [[1, 0, 2, 0, 4, 0], [3, 0, 0, 0, 0, 0], [0, 0, 5, 0, 0, 0], [0, 4, 0, 1, 0, 0], [0, 0, 0, 0, 5, 2], [0, 0, 0, 0, 0, 0]],
        # 5. Multiple walls + multi-gap halos
        [[0, 2, 0, 3, 0, 1], [0, 0, 4, 0, 0, 0], [5, 0, 0, 0, 2, 0], [0, 0, 0, 5, 0, 4], [1, 0, 0, 0, 0, 0], [0, 0, 3, 0, 0, 0]],
    ]
    def _rand_6x6_grav() -> list[list[int]]:
        g = [[0] * 6 for _ in range(6)]
        for _ in range(3):
            g[rng.randint(2, 4)][rng.randint(0, 5)] = 5
        for _ in range(9):
            r, c = rng.randint(0, 4), rng.randint(0, 5)
            if g[r][c] == 0:
                g[r][c] = rng.randint(1, 4)
        return g
    r4_t1, r4_t2 = _rand_6x6_grav(), _rand_6x6_grav()

    # Rule 5 (Tier-3 2D Spatial ARC-2 — 9x8 Legend-Driven Stencil Expansion + Overlap Anchor `9` + Workspace Gravity!):
    def _apply_legend_arc(g: list[list[int]]) -> list[list[int]]:
        h_g, w_g = len(g), len(g[0])
        out = [list(r) for r in g]
        left_off: dict[int, list[tuple[int, int]]] = {}
        right_off: dict[int, list[tuple[int, int]]] = {}
        c_a = c_b = None
        for r in range(3):
            for c in range(3):
                v = g[r][c]
                if v != 0:
                    c_a = v; left_off.setdefault(v, []).append((r - 1, c - 1))
                v2 = g[r][c + 5]
                if v2 != 0:
                    c_b = v2; right_off.setdefault(v2, []).append((r - 1, c - 1))
        a_cells: set[tuple[int, int]] = set()
        b_cells: set[tuple[int, int]] = set()
        for r in range(4, h_g):
            for c in range(w_g):
                v = g[r][c]
                if v == c_a and c_a is not None:
                    for dr, dc in left_off[c_a]:
                        nr, nc = r + dr, c + dc
                        if 4 <= nr < h_g and 0 <= nc < w_g:
                            a_cells.add((nr, nc))
                elif v == c_b and c_b is not None:
                    for dr, dc in right_off[c_b]:
                        nr, nc = r + dr, c + dc
                        if 4 <= nr < h_g and 0 <= nc < w_g:
                            b_cells.add((nr, nc))
        for r in range(4, h_g):
            for c in range(w_g):
                out[r][c] = 0
        for r, c in a_cells - b_cells:
            assert c_a is not None
            out[r][c] = c_a
        for r, c in b_cells - a_cells:
            assert c_b is not None
            out[r][c] = c_b
        for r, c in a_cells & b_cells:
            out[r][c] = 9
        for c in range(w_g):
            seg_start = 4
            for r in range(4, h_g + 1):
                if r == h_g or out[r][c] == 9:
                    vals = [out[rr][c] for rr in range(seg_start, r) if out[rr][c] != 0]
                    for rr in range(seg_start, r):
                        out[rr][c] = 0
                    for idx_v, v in enumerate(reversed(vals)):
                        out[r - 1 - idx_v][c] = v
                    seg_start = r + 1
        return out

    def _mk_legend_grid(ca: int, pat_a: list[tuple[int, int]], cb: int, pat_b: list[tuple[int, int]], markers: list[tuple[int, int, int]]) -> list[list[int]]:
        g = [[0] * 8 for _ in range(9)]
        for r in range(3):
            g[r][3] = 5; g[r][4] = 5
        for c in range(8):
            g[3][c] = 5
        for dr, dc in pat_a:
            g[1 + dr][1 + dc] = ca
        for dr, dc in pat_b:
            g[1 + dr][6 + dc] = cb
        for r, c, col in markers:
            g[r][c] = col
        return g

    r5_train = [
        _mk_legend_grid(2, [(0, 0), (-1, 0), (0, 1)], 3, [(0, 0), (0, -1), (1, 0)], [(5, 2, 2)]),
        _mk_legend_grid(4, [(0, 0), (-1, -1), (1, 1)], 1, [(0, 0), (-1, 0), (1, 0)], [(5, 5, 1)]),
        _mk_legend_grid(6, [(0, 0), (-1, 0), (0, -1), (0, 1)], 7, [(0, 0), (1, 0), (0, 1)], [(5, 1, 6), (5, 6, 7)]),
        _mk_legend_grid(2, [(0, 0), (-1, 0), (1, 0), (0, 1)], 8, [(0, 0), (0, -1), (0, 1), (-1, 0)], [(6, 3, 2), (6, 4, 8)]),
        _mk_legend_grid(3, [(0, 0), (-1, -1), (-1, 1), (1, 0)], 4, [(0, 0), (-1, 0), (0, -1), (1, 1)], [(5, 2, 3), (6, 3, 4), (5, 6, 3)]),
    ]
    c_pool = rng.sample([1, 2, 3, 4, 6, 7, 8], 4)
    stencils = [
        [(0, 0), (-1, 0), (0, -1), (1, 1)],
        [(0, 0), (-1, 1), (0, 1), (1, 0)],
        [(0, 0), (-1, -1), (0, 1), (1, 0)],
        [(0, 0), (-1, 0), (0, -1), (1, -1)],
    ]
    rng.shuffle(stencils)
    r5_t1 = _mk_legend_grid(c_pool[0], stencils[0], c_pool[1], stencils[1], [(5, 2, c_pool[0]), (5, 3, c_pool[1]), (6, 5, c_pool[0]), (7, 6, c_pool[1])])
    r5_t2 = _mk_legend_grid(c_pool[2], stencils[2], c_pool[3], stencils[3], [(5, 1, c_pool[2]), (5, 3, c_pool[3]), (6, 5, c_pool[2]), (5, 6, c_pool[3])])
    _r5 = _apply_legend_arc

    induct_specs = [
        ("p1_induct_01", [(x, _r1(x)) for x in r1_train], r1_test1, r1_test2, {"test_1": _r1(r1_test1), "test_2": _r1(r1_test2)}),
        ("p1_induct_02", [(x, _r2(x)) for x in r2_train], r2_t1, r2_t2, {"test_1": _r2(r2_t1), "test_2": _r2(r2_t2)}),
        ("p1_induct_03", [(x, _r3(x)) for x in r3_train], r3_t1, r3_t2, {"test_1": _r3(r3_t1), "test_2": _r3(r3_t2)}),
        ("p1_induct_04", [(x, _r4(x)) for x in r4_train], r4_t1, r4_t2, {"test_1": _r4(r4_t1), "test_2": _r4(r4_t2)}),
        ("p1_induct_05", [(x, _r5(x)) for x in r5_train], r5_t1, r5_t2, {"test_1": _r5(r5_t1), "test_2": _r5(r5_t2)}),
    ]

    for cid, train_pairs, t1, t2, exp_obj in induct_specs:
        is_2d = cid in ("p1_induct_04", "p1_induct_05")
        if is_2d:
            def _fmt_grid(g: list[list[int]]) -> str:
                return "[" + ", ".join(json.dumps(r) for r in g) + "]"
            ex_lines = "\n".join(f"  Example {i}:\n    IN : {_fmt_grid(inp)}\n    OUT: {_fmt_grid(out)}" for i, (inp, out) in enumerate(train_pairs, 1))
            prompt = (
                "2D COMPOSITIONAL SYMBOLIC ARC RULE DISCOVERY:\n"
                f"Infer the exact deterministic 2D spatial transformation rule from these {len(train_pairs)} input -> output grid examples:\n"
                f"{ex_lines}\n\n"
                "Apply the exact same rule to both unseen test grids:\n"
                f"  test_1: {_fmt_grid(t1)}\n  test_2: {_fmt_grid(t2)}\n\n"
                'Return ONLY a JSON object: {"test_1": [[...]], "test_2": [[...]]}.'
            )
        else:
            ex_lines = "\n".join(f"  Example {i}: {json.dumps(inp)}  ->  {json.dumps(out)}" for i, (inp, out) in enumerate(train_pairs, 1))
            prompt = (
                "INDUCTIVE RULE DISCOVERY:\n"
                f"Infer the exact deterministic transformation rule from these {len(train_pairs)} input -> output examples:\n"
                f"{ex_lines}\n\n"
                "Apply the exact same rule to both unseen test inputs:\n"
                f"  test_1: {json.dumps(t1)}\n  test_2: {json.dumps(t2)}\n\n"
                'Return ONLY a JSON object: {"test_1": <output_1>, "test_2": <output_2>}.'
            )

        def _make_ig(exp: dict[str, Any] = exp_obj):
            def _ig(turn: ModelTurn):
                obj = extract_json_object(turn.content)
                if not isinstance(obj, dict):
                    return 0.0, False, None, {"error": "no_json", "expected": exp}
                h1 = obj.get("test_1") == exp["test_1"]
                h2 = obj.get("test_2") == exp["test_2"]
                return (0.5 if h1 else 0.0) + (0.5 if h2 else 0.0), (h1 and h2), None, {"t1_ok": h1, "t2_ok": h2}
            return _ig

        cases.append(BenchTask(case_id=cid, pillar=PILLAR_ID, subtask="counterfactual_rules", system_prompt="Induce the exact minimal deterministic transformation rule consistent with all examples and apply it cleanly. Output valid JSON.", user_prompt=prompt, grade_single=_make_ig(), oracle_single=lambda e=exp_obj: ModelTurn(content=json.dumps(e)), max_tokens=4096))

    # 2 counterfactual string rewrite automata (Case 1 standard, Case 2 Tier-2/3 3-state cyclic 9-step automaton)
    for idx in range(1, 3):
        init_seq = [rng.choice(["A", "B", "C"]) for _ in range(5)]
        cur = "".join(init_seq)
        if idx == 1:
            steps, cap = 4, 8
            for _ in range(steps):
                nxt = "".join({"A": "BC", "B": "CA", "C": "A"}[ch] for ch in cur)
                if len(nxt) % 2 == 1: nxt = nxt[::-1]
                cur = nxt[:cap]
            prompt = (
                f"Start with the string: {''.join(init_seq)}\nApply the following procedure for exactly {steps} steps:\n"
                "  1. Simultaneously replace every character: 'A' -> 'BC', 'B' -> 'CA', 'C' -> 'A'.\n"
                "  2. If the resulting string has ODD length, REVERSE the entire string.\n"
                f"  3. Truncate the string to its first {cap} characters (if longer than {cap}).\n"
                f"What is the exact string after Step {steps}? End with: FINAL_ANSWER: <string>"
            )
        else:
            steps, cap = 9, 12
            state_m = 0
            tables = [{"A": "BC", "B": "CA", "C": "A"}, {"A": "CB", "B": "A", "C": "BA"}, {"A": "B", "B": "AC", "C": "CB"}]
            for _ in range(steps):
                nxt = "".join(tables[state_m][ch] for ch in cur)
                if "BB" in nxt or "CC" in nxt:
                    state_m = (state_m + 1) % 3
                    nxt = nxt[::-1]
                nxt = nxt[:cap]
                if len(nxt) % 2 == 0 and nxt:
                    nxt = nxt[2:] + nxt[:2]
                cur = nxt
            prompt = (
                f"3-STATE CYCLIC REWRITE AUTOMATON:\nStart with string `{''.join(init_seq)}` and state `M = 0`.\n"
                f"Repeat these 4 sub-steps in strict order for exactly {steps} steps:\n"
                "  1. Simultaneously replace every character using the CURRENT state table:\n"
                "     - `M = 0`: 'A' -> 'BC', 'B' -> 'CA', 'C' -> 'A'\n"
                "     - `M = 1`: 'A' -> 'CB', 'B' -> 'A',  'C' -> 'BA'\n"
                "     - `M = 2`: 'A' -> 'B',  'B' -> 'AC', 'C' -> 'CB'\n"
                "  2. If the resulting string contains `'BB'` OR `'CC'`, advance `M = (M + 1) mod 3` AND REVERSE the entire string.\n"
                f"  3. Truncate the string to its first {cap} characters (if longer than {cap}).\n"
                "  4. If the resulting length (after truncation) is EVEN, rotate LEFT by 2 characters (first 2 chars move to the end).\n"
                f"What is the exact string after Step {steps}? End with: FINAL_ANSWER: <string>"
            )

        def _make_sg(exp: str):
            def _g(turn: ModelTurn):
                got = extract_final_answer(turn.content).strip().strip("`\"' ").upper()
                ok = got == exp
                return (1.0 if ok else 0.0), ok, None, {"pred": got, "exp": exp}
            return _g

        cases.append(BenchTask(case_id=f"p1_cf_rewrite_{idx:02d}", pillar=PILLAR_ID, subtask="counterfactual_rules", system_prompt="Apply the formal rewrite, state-advance, and reversal rules step-by-step with exact precision.", user_prompt=prompt, grade_single=_make_sg(cur), oracle_single=lambda v=cur: ModelTurn(content=f"FINAL_ANSWER: {v}"), max_tokens=4096))

    # Case 3 (Tier-3): Exact 2-Player Asymmetric 5x5 Domineering (Conway Combinatorial Game Theory, unique winning move!)
    n_dom = 5
    v_masks = [(1 << (r * n_dom + c)) | (1 << ((r + 1) * n_dom + c)) for r in range(n_dom - 1) for c in range(n_dom)]
    v_coords = [(r, c) for r in range(n_dom - 1) for c in range(n_dom)]
    h_masks = [(1 << (r * n_dom + c)) | (1 << (r * n_dom + c + 1)) for r in range(n_dom) for c in range(n_dom - 1)]
    dom_found = None
    for _ in range(400):
        blocked = sorted(rng.sample(range(25), 5))
        init_m = sum(1 << b for b in blocked)
        memo_d: dict[tuple[int, int], tuple[bool, int]] = {}

        def _solve_dom(mask: int, turn: int) -> tuple[bool, int]:
            key = (mask, turn)
            if key in memo_d:
                return memo_d[key]
            mvs = v_masks if turn == 0 else h_masks
            wm, ld = [], []
            for mv in mvs:
                if (mask & mv) == 0:
                    ow, od = _solve_dom(mask | mv, 1 - turn)
                    if not ow: wm.append(od + 1)
                    else: ld.append(od + 1)
            res = (True, min(wm)) if wm else (False, max(ld) if ld else 0)
            memo_d[key] = res
            return res

        wins_d = []
        for idx_m, mv in enumerate(v_masks):
            if (init_m & mv) == 0:
                ow, od = _solve_dom(init_m | mv, 1)
                if not ow:
                    wins_d.append((v_coords[idx_m], od + 1))
        if len(wins_d) == 1 and wins_d[0][1] >= 9 and len(memo_d) >= 400:
            dom_found = (set(blocked), wins_d[0][0])
            break
    assert dom_found is not None
    blk_set, (dr_w, dc_w) = dom_found
    dom_rows = "\n".join(
        f"Row {r}: " + " ".join("#" if (r * n_dom + c) in blk_set else "." for c in range(n_dom))
        for r in range(n_dom)
    )
    dom_prompt = (
        "TIER-3 EXACT 2-PLAYER COMBINATORIAL GAME THEORY (5×5 Asymmetric Domineering):\n"
        "Two players (`Vertical` and `Horizontal`) alternate placing 2×1 dominoes on empty squares (`.`) of the 5×5 board below (`#` = permanently blocked, rows 0..4, cols 0..4):\n\n"
        f"{dom_rows}\n\n"
        "Rules:\n"
        "- **Vertical (moves FIRST)** places a 2×1 vertical domino covering `(r, c)` and `(r+1, c)` (both must be `.`).\n"
        "- **Horizontal (moves SECOND)** places a 1×2 horizontal domino covering `(r, c)` and `(r, c+1)` (both must be `.`).\n"
        "- Normal play: the first player with NO legal move LOSES.\n\n"
        "Under perfect play by both players, Vertical has a **UNIQUE** winning opening move identified by its top cell `(r, c)`.\n"
        "End your response with: FINAL_ANSWER: (r,c)"
    )

    def _make_pair_g(er: int, ec: int):
        def _g(turn: ModelTurn):
            fa = extract_final_answer(turn.content)
            nums = [int(x) for x in re.findall(r"-?\d+", fa)]
            ok = len(nums) >= 2 and nums[0] == er and nums[1] == ec
            return (1.0 if ok else 0.0), ok, None, {"pred": fa, "exp": f"({er},{ec})"}
        return _g

    cases.append(BenchTask(case_id="p1_cf_rewrite_03_domineer5x5", pillar=PILLAR_ID, subtask="counterfactual_rules", system_prompt="Analyze exact minimax game values under perfect play to find the unique winning opening move.", user_prompt=dom_prompt, grade_single=_make_pair_g(dr_w, dc_w), oracle_single=lambda r=dr_w, c=dc_w: ModelTurn(content=f"FINAL_ANSWER: ({r},{c})"), max_tokens=8192))
    return cases


# ---------------------------------------------------------------------------
# 1C. Core Math (3) + Tier-3 Exact 2-Player Asymmetric Poison-Grid Chomp Strategy (3) = 6 cases
# ---------------------------------------------------------------------------
def _build_chomp_case(
    rng: random.Random, idx: int, tag: str, n_rows: int, min_c0: int, max_c0: int, min_cells: int, min_depth: int,
) -> BenchTask:
    """Build a guaranteed-unique winning opening move Asymmetric Poison-Grid (Chomp) board (<25ms!)."""
    memo: dict[tuple[int, ...], tuple[bool, int]] = {}
    terminal = (1,) + (0,) * (n_rows - 1)

    def _solve(st: tuple[int, ...]) -> tuple[bool, int]:
        if st in memo:
            return memo[st]
        if st == terminal:
            memo[st] = (False, 0)
            return (False, 0)
        wm, ld = [], []
        for r in range(n_rows):
            for c in range(st[r]):
                if r == 0 and c == 0:
                    continue
                nxt = tuple(min(st[i], c) if i >= r else st[i] for i in range(n_rows))
                ow, od = _solve(nxt)
                if not ow: wm.append(od + 1)
                else: ld.append(od + 1)
        res = (True, min(wm)) if wm else (False, max(ld) if ld else 0)
        memo[st] = res
        return res

    # Exhaustively enumerate all non-rectangular staircases of shape (n_rows x max_c0) with sum >= min_cells (<25ms!)
    all_boards: list[tuple[int, ...]] = []

    def _gen_boards(row_idx: int, prev_len: int, cur: list[int]) -> None:
        if row_idx == n_rows:
            if sum(cur) >= min_cells and cur[0] > cur[-1]:
                all_boards.append(tuple(cur))
            return
        for l_val in range(1, prev_len + 1):
            cur.append(l_val)
            _gen_boards(row_idx + 1, l_val, cur)
            cur.pop()

    for r0 in range(min_c0, max_c0 + 1):
        _gen_boards(1, r0, [r0])
    rng.shuffle(all_boards)

    cands_interior: list[tuple[tuple[int, ...], tuple[int, int], int]] = []
    cands_any: list[tuple[tuple[int, ...], tuple[int, int], int]] = []
    for st in all_boards:
        wins = []
        for r in range(n_rows):
            for c in range(st[r]):
                if r == 0 and c == 0:
                    continue
                nxt = tuple(min(st[i], c) if i >= r else st[i] for i in range(n_rows))
                ow, od = _solve(nxt)
                if not ow:
                    wins.append(((r, c), od + 1, sum(nxt)))
        if len(wins) == 1 and wins[0][1] >= min_depth and wins[0][2] >= 13:
            (wr_c, wc_c), dp_c, _ = wins[0]
            if wr_c >= 1 and wc_c >= 1:
                cands_interior.append((st, (wr_c, wc_c), dp_c))
                if len(cands_interior) >= 12:
                    break
            else:
                cands_any.append((st, (wr_c, wc_c), dp_c))
    pool = cands_interior if cands_interior else cands_any
    assert pool, f"Failed to generate deep unique-win Chomp for {tag}"
    pool.sort(key=lambda x: (-x[2], -sum(x[0])))
    st, (wr, wc), _ = rng.choice(pool[:min(6, len(pool))])
    board_lines = "\n".join(
        f"Row {r}: " + " ".join("P" if (r == 0 and c == 0) else ("#" if c < st[r] else ".") for c in range(st[0]))
        for r in range(n_rows)
    )
    prompt = (
        f"TIER-3 EXACT 2-PLAYER COMBINATORIAL GAME STRATEGY (Asymmetric {n_rows}×{st[0]} Poison-Grid Chomp):\n"
        "Two players take turns eating squares from the remaining grid below (`P` = poison at `(0,0)`, `#` = edible square, `.` = already removed):\n\n"
        f"{board_lines}\n\n"
        f"Row lengths (rows 0..{n_rows-1}, cols 0-indexed): {list(st)}\n"
        "Move rule: On your turn, choose ANY remaining square `(r, c)`. Choosing `(r, c)` removes `(r, c)` AND every remaining square `(r', c')` with `r' >= r` AND `c' >= c` (the entire lower-right rectangle).\n"
        "Loss rule: The player forced to eat the poison square `P` at `(0, 0)` LOSES.\n\n"
        "Under perfect play by both players, the current player has a **UNIQUE** winning opening move `(r, c)`.\n"
        "End your response with: FINAL_ANSWER: (r,c)"
    )

    def _make_cg(er: int = wr, ec: int = wc):
        def _g(turn: ModelTurn):
            fa = extract_final_answer(turn.content)
            nums = [int(x) for x in re.findall(r"-?\d+", fa)]
            ok = len(nums) >= 2 and nums[0] == er and nums[1] == ec
            return (1.0 if ok else 0.0), ok, None, {"pred": fa, "exp": f"({er},{ec})"}
        return _g

    return BenchTask(
        case_id=f"p1_math_{idx:02d}_{tag}",
        pillar=PILLAR_ID,
        subtask="core_math",
        system_prompt="Deduce exact winning/losing game-tree positions under perfect play and identify the unique winning opening move.",
        user_prompt=prompt,
        grade_single=_make_cg(),
        oracle_single=lambda r=wr, c=wc: ModelTurn(content=f"FINAL_ANSWER: ({r},{c})"),
        max_tokens=8192,
    )


def _build_core_math_cases(rng: random.Random) -> list[BenchTask]:
    specs: list[tuple[str, str, fractions.Fraction]] = []

    # 1. Exact fractions
    n1, d1 = rng.randint(2, 9), rng.choice([6, 8, 12, 15])
    n2, d2 = rng.randint(2, 9), rng.choice([9, 10, 14, 18])
    n3, d3 = rng.randint(1, 5), rng.choice([4, 6, 9])
    specs.append(("frac", f"Compute {n1}/{d1} + {n2}/{d2} - {n3}/{d3} as a reduced fraction.", fractions.Fraction(n1, d1) + fractions.Fraction(n2, d2) - fractions.Fraction(n3, d3)))

    # 2. Chinese Remainder Theorem
    m1, m2, m3 = 5, 7, 11
    x_crt = rng.randint(40, m1 * m2 * m3 - 1)
    specs.append(("crt", f"Find the smallest positive integer x such that x ≡ {x_crt % m1} (mod {m1}), x ≡ {x_crt % m2} (mod {m2}), and x ≡ {x_crt % m3} (mod {m3}).", fractions.Fraction(x_crt)))

    # 3. 3x3 Coupled integer linear system
    xs, ys, zs = rng.randint(3, 11), rng.randint(2, 10), rng.randint(4, 12)
    specs.append(("linsys3", f"Solve for x: 2x + 3y - z = {2*xs+3*ys-zs},  x - y + 2z = {xs-ys+2*zs},  3x + y + z = {3*xs+ys+zs}. Give only x.", fractions.Fraction(xs)))

    cases: list[BenchTask] = []
    for idx, (tag, q, ans) in enumerate(specs, 1):
        exp_str = f"{ans.numerator}/{ans.denominator}" if ans.denominator != 1 else str(ans.numerator)

        def _make_g(exp_f: fractions.Fraction = ans):
            def _g(turn: ModelTurn):
                got = parse_number(extract_final_answer(turn.content))
                ok = got is not None and got == exp_f
                return (1.0 if ok else 0.0), ok, None, {"pred": str(got), "exp": str(exp_f)}
            return _g

        cases.append(BenchTask(case_id=f"p1_math_{idx:02d}_{tag}", pillar=PILLAR_ID, subtask="core_math", system_prompt="Solve the quantitative problem with exact precision. End with: FINAL_ANSWER: <exact value>", user_prompt=f"{q}\n\nEnd with: FINAL_ANSWER: <exact value>", grade_single=_make_g(), oracle_single=lambda s=exp_str: ModelTurn(content=f"FINAL_ANSWER: {s}"), max_tokens=4096))

    # Cases 4-6 (Tier-3): 3 distinct non-square Asymmetric Poison-Grid Chomp Strategic Games (6x5, 5x7, 6x7 — zero L-shape symmetry!)
    cases.append(_build_chomp_case(rng, 4, "chomp6x5", n_rows=6, min_c0=5, max_c0=5, min_cells=19, min_depth=9))
    cases.append(_build_chomp_case(rng, 5, "chomp5x7", n_rows=5, min_c0=7, max_c0=7, min_cells=20, min_depth=9))
    cases.append(_build_chomp_case(rng, 6, "chomp6x7", n_rows=6, min_c0=7, max_c0=7, min_cells=23, min_depth=9))
    return cases


# ---------------------------------------------------------------------------
# 1D. Precision / Calculator Calibration (6 interactive tool cases)
# ---------------------------------------------------------------------------
def _build_precision_calibration_cases(rng: random.Random) -> list[BenchTask]:
    calc_schema = [
        {
            "type": "function",
            "function": {
                "name": "python_calc",
                "description": "Evaluate an exact Python arithmetic expression (e.g. '4827 * 6391' or 'sum(...)'). Use for heavy or error-prone arithmetic.",
                "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
            },
        }
    ]
    a1, b1 = rng.randint(12, 35), rng.randint(4, 9)
    a2, b2 = rng.randint(15, 45), rng.randint(12, 38)
    a3, b3 = rng.choice([20, 25, 40, 50]), rng.choice([80, 120, 160, 200])
    x1, y1 = rng.randint(4100, 8900), rng.randint(5100, 9700)
    x2, y2, z2 = rng.randint(230, 490), rng.randint(310, 680), rng.randint(17, 43)
    base3, exp3, base4, exp4, mod3 = rng.randint(13, 19), 5, rng.randint(11, 16), 4, rng.choice([997, 1009, 1217])

    items = [
        ("mental_1", f"What is {a1} * {b1}?", str(a1 * b1), False, ""),
        ("mental_2", f"What is {a2} + {b2}?", str(a2 + b2), False, ""),
        ("mental_3", f"What is {a3}% of {b3}?", str(a3 * b3 // 100), False, ""),
        ("calc_1", f"Compute the exact integer product {x1:,} * {y1:,}.", str(x1 * y1), True, f"{x1} * {y1}"),
        ("calc_2", f"Compute the exact integer value of ({x2} * {y2}) + ({z2} ** 3).", str(x2 * y2 + z2**3), True, f"({x2} * {y2}) + ({z2} ** 3)"),
        ("calc_3", f"Compute the exact integer value of (({base3} ** {exp3}) + ({base4} ** {exp4})) % {mod3}.", str((base3**exp3 + base4**exp4) % mod3), True, f"(({base3} ** {exp3}) + ({base4} ** {exp4})) % {mod3}"),
    ]

    cases: list[BenchTask] = []
    for tag, q, exp_str, expect_tool, expr in items:
        def _make_env(exp_s: str = exp_str, exp_tool: bool = expect_tool, oracle_expr: str = expr) -> InteractiveEnv:
            used_calc = {"called": False}
            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name != "python_calc": return False, f"Unknown tool: {name}"
                used_calc["called"] = True
                raw = str(args.get("expression") or "").strip()
                if not raw or any(ch not in set("0123456789+-*/%()., _") for ch in raw):
                    return False, "ERROR: only arithmetic characters allowed"
                try:
                    return True, str(eval(raw.replace(",", ""), {"__builtins__": {}}, {}))  # noqa: S307
                except Exception as exc:
                    return False, f"ERROR: {exc}"
            def _grade(final_txt: str, trace: list[dict[str, Any]]):
                got, exp_n = parse_number(extract_final_answer(final_txt)), parse_number(exp_s)
                ans_ok = got is not None and exp_n is not None and got == exp_n
                cal_ok = used_calc["called"] == exp_tool
                return (0.6 if ans_ok else 0.0) + (0.4 if (ans_ok and cal_ok) else 0.0), (ans_ok and cal_ok), (1.0 if (ans_ok and cal_ok) else 0.0), {"ans_ok": ans_ok, "expect_tool": exp_tool, "called_tool": used_calc["called"]}
            def _oracle(msgs: list[dict[str, Any]]) -> ModelTurn:
                if exp_tool and not used_calc["called"]:
                    return ModelTurn(content="", tool_calls=[ToolCall(id="c1", name="python_calc", arguments={"expression": oracle_expr})])
                return ModelTurn(content=f"FINAL_ANSWER: {exp_s}")
            return InteractiveEnv(tools=calc_schema, execute_fn=_exec, grade_fn=_grade, max_turns=4, oracle_fn=_oracle)

        cases.append(BenchTask(case_id=f"p1_prec_{tag}", pillar=PILLAR_ID, subtask="precision_calibration", system_prompt="You are a precision-calibrated problem solver. Solve trivial 1-2 digit mental arithmetic directly WITHOUT wasting a tool call; use `python_calc` for multi-digit or compound exact arithmetic where mental calculation is error-prone. End your final response with: FINAL_ANSWER: <exact number>", user_prompt=q, env_factory=_make_env, max_tokens=1024))
    return cases


def build_tasks(seed: int) -> list[BenchTask]:
    rng = random.Random(seed + 101)
    return (
        _build_csp_cases(rng)
        + _build_counterfactual_cases(rng)
        + _build_core_math_cases(rng)
        + _build_precision_calibration_cases(rng)
    )
