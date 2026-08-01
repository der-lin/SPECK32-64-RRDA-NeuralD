"""SPECK32/64 MILP model for automated differential search — clean rebuild.

EDUCATIONAL ONLY — NOT FOR PRODUCTION USE.
"""

from __future__ import annotations

from typing import List, Tuple, Optional

import mip

from .arx_constraints import add_modular_addition_constraints, add_xor_constraint

WORD_BITS = 16
ALPHA = 7
BETA = 2


def _add_xor3(m: mip.Model, a: mip.Var, b: mip.Var, cc: mip.Var, out: mip.Var) -> None:
    """out = a ⊕ b ⊕ cc via two 2-input XOR constraints."""
    t = m.add_var(var_type=mip.BINARY)
    add_xor_constraint(m, a, b, t)
    add_xor_constraint(m, t, cc, out)


def build_speck_milp(rounds: int, fix_input: Optional[Tuple[int, int]] = None):
    """Build SPECK32/64 MILP model for 'rounds' rounds of encryption.

    Variables:
      dx[r][b], dy[r][b]: XOR diffs at round r, bit b (r=0..rounds)
      dz[r][b]: Δ((x_r>>>7) ⊞ y_r) after addition, before key XOR
      w[r][b]: Δ(y_r <<< 2 ⊕ x_{r+1}) for y output
      act[r]: binary, 1 iff the addition at round r is active

    Returns (model, var_dicts) where var_dicts has keys:
      dx, dy, dz, act — each is list-of-lists.
    """
    m = mip.Model(solver_name=mip.CBC)
    m.verbose = 0

    dx = []
    dy = []
    for r in range(rounds + 1):
        dx.append([m.add_var(var_type=mip.BINARY, name=f"dx_{r}_{b}") for b in range(WORD_BITS)])
        dy.append([m.add_var(var_type=mip.BINARY, name=f"dy_{r}_{b}") for b in range(WORD_BITS)])

    dz = []
    act = []
    for r in range(rounds):
        dz.append([m.add_var(var_type=mip.BINARY, name=f"dz_{r}_{b}") for b in range(WORD_BITS)])
        act.append(m.add_var(var_type=mip.BINARY, name=f"act_{r}"))

    # ---- Per-round constraints ----
    for r in range(rounds):
        # ROTR 7 of dx[r]: dx_rot[b] = dx[r][(b+ALPHA) % WORD_BITS]
        dx_rot = [dx[r][(b + ALPHA) % WORD_BITS] for b in range(WORD_BITS)]

        # --- Modular addition: (dx_rot ⊞ dy[r]) → dz[r] ---
        add_modular_addition_constraints(
            m, da_vec=dx_rot, db_vec=dy[r], dz_vec=dz[r],
            active_flag=act[r], prefix=f"a{r}_",
        )

        # Δx_{r+1} = dz[r]   (key XOR: Δk=0 → diff unchanged)
        for b in range(WORD_BITS):
            m += (dx[r + 1][b] == dz[r][b])

        # ROTL 2 of dy[r]: dy_shift[b] = dy[r][(b - BETA) mod 16] = dy[r][(b+14)%16]
        dy_shift = [dy[r][(b + WORD_BITS - BETA) % WORD_BITS] for b in range(WORD_BITS)]

        # Δy_{r+1}[b] = dy_shift[b] ⊕ dx_{r+1}[b]
        for b in range(WORD_BITS):
            add_xor_constraint(m, dy_shift[b], dx[r + 1][b], dy[r + 1][b])

    # ---- Fix input if specified ----
    if fix_input is not None:
        in_x, in_y = fix_input
        for b in range(WORD_BITS):
            m += (dx[0][b] == ((in_x >> b) & 1))
            m += (dy[0][b] == ((in_y >> b) & 1))
    else:
        # At least one input bit non-zero
        s = mip.LinExpr()
        for b in range(WORD_BITS):
            s += dx[0][b] + dy[0][b]
        m += (s >= 1)

    # ---- Objective: minimize active additions ----
    obj = mip.LinExpr()
    for r in range(rounds):
        obj += act[r]
    m.objective = mip.minimize(obj)

    vars_dict = {"dx": dx, "dy": dy, "dz": dz, "act": act}
    return m, vars_dict


def extract_path(rounds: int, vars_dict: dict) -> List[Tuple[int, int]]:
    """Extract differential path from solved model variables."""
    dx = vars_dict["dx"]
    dy = vars_dict["dy"]
    path = []
    for r in range(rounds + 1):
        xv = 0
        yv = 0
        for b in range(WORD_BITS):
            if dx[r][b].x is not None and dx[r][b].x > 0.5:
                xv |= (1 << b)
            if dy[r][b].x is not None and dy[r][b].x > 0.5:
                yv |= (1 << b)
        path.append((xv, yv))
    return path


def print_path(rounds: int, path: List[Tuple[int, int]], act: list = None):
    """Pretty-print a differential path."""
    print(f"\n  SPECK32/64 — {rounds}-round differential path:")
    print(f"  {'Round':<6} {'Δx (left)':<22} {'Δy (right)':<22}")
    print(f"  {'-'*6} {'-'*22} {'-'*22}")
    for r, (xv, yv) in enumerate(path):
        active_str = ""
        if act and r < len(act) and act[r].x is not None and act[r].x > 0.5:
            active_str = " [ACTIVE]"
        print(f"  {r:<6} 0x{xv:04x} ({xv:5d})      0x{yv:04x} ({yv:5d}){active_str}")


# ---- Convenience wrappers ----

def search_fixed(rounds: int, dx_in: int, dy_in: int, timeout: float = 60.0):
    """Search for path with fixed input differential."""
    m, vd = build_speck_milp(rounds, fix_input=(dx_in, dy_in))
    status = m.optimize(max_seconds=timeout)
    if status not in (mip.OptimizationStatus.OPTIMAL,
                      mip.OptimizationStatus.FEASIBLE):
        return None, status
    path = extract_path(rounds, vd)
    return path, status


def search_free(rounds: int, timeout: float = 120.0):
    """Search for optimal path with free input differential."""
    m, vd = build_speck_milp(rounds, fix_input=None)
    status = m.optimize(max_seconds=timeout)
    if status not in (mip.OptimizationStatus.OPTIMAL,
                      mip.OptimizationStatus.FEASIBLE):
        return None, status
    path = extract_path(rounds, vd)
    return path, status
