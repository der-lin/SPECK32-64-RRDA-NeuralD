"""MILP search: Step A — minimize active adder count (truncated model).

EDUCATIONAL ONLY — NOT FOR PRODUCTION USE.

Fast search for differential paths with fewest active modular additions.
Uses the truncated differential model (approximate carry propagation).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .speck_model import SpeckMILP, WORD_BITS
import mip


def search_top_k_paths(
    rounds: int,
    top_k: int = 10,
    max_seconds_per: float = 60.0,
) -> List[Dict]:
    """Step A: Find top-K differential paths by iteratively excluding found ones.

    Uses the truncated MILP model to find paths with fewest active adders.
    After each solution, adds constraint to exclude it, and resolves.

    Args:
        rounds: Number of SPECK rounds.
        top_k: Number of distinct paths to find.
        max_seconds_per: Time limit per MILP solve.

    Returns:
        List of dicts with keys: input_diff, path, active_count, solve_time.
    """
    results = []
    seen_inputs = set()

    for k in range(top_k):
        model = SpeckMILP(rounds=rounds)
        model.free_input_differential()
        model.set_min_active_objective()

        # Exclude previously found input diffs: forbid exact match
        for prev_in in seen_inputs:
            px, py = prev_in
            diff_sum = mip.LinExpr()
            for b in range(WORD_BITS):
                pbx = (px >> b) & 1
                pby = (py >> b) & 1
                # |dx[b] - pxb| + |dy[b] - pyb|
                t1 = model.model.add_var(var_type=mip.BINARY)
                t2 = model.model.add_var(var_type=mip.BINARY)
                model.model += (model.dx[0][b] - pbx <= t1)
                model.model += (pbx - model.dx[0][b] <= t1)
                model.model += (model.dy[0][b] - pby <= t2)
                model.model += (pby - model.dy[0][b] <= t2)
                diff_sum += t1 + t2
            model.model += (diff_sum >= 1)

        status = model.solve(max_seconds=max_seconds_per)
        if status not in (mip.OptimizationStatus.OPTIMAL,
                          mip.OptimizationStatus.FEASIBLE):
            break

        path = model.extract_differential()
        input_diff = path[0]
        seen_inputs.add(input_diff)
        active_count = int(sum(1 for r in range(model.rounds)
                               if model.active[r].x is not None and model.active[r].x > 0.5))

        results.append({
            "rank": k + 1,
            "input_diff": input_diff,
            "input_diff_hex": (f"0x{input_diff[0]:04x}", f"0x{input_diff[1]:04x}"),
            "path": path,
            "active_rounds": active_count,
            "rounds": rounds,
        })

    return results


def step_a_search(rounds: int, top_k: int = 5) -> List[Dict]:
    """Convenience wrapper for Step A search.

    Returns top-K paths sorted by active count.
    """
    results = search_top_k_paths(rounds=rounds, top_k=top_k)
    results.sort(key=lambda r: r["active_rounds"])
    return results
