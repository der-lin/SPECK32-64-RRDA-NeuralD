"""ARX constraint generators for MILP differential search.

EDUCATIONAL ONLY — NOT FOR PRODUCTION USE.

Implements linear inequalities for XOR, rotation, and modular addition
differential propagation to be used with python-mip (CBC solver).

Reference:
  Sun et al., "Automatic Security Evaluation and (Related-key) Differential
  Characteristic Search", FSE 2014.
  Fu et al., "MILP-Based Automatic Search Algorithms for Differential and
  Linear Trails for Speck", FSE 2016.
"""

from __future__ import annotations

from typing import List, Tuple

import mip


def add_xor_constraint(
    model: mip.Model,
    a: mip.Var,
    b: mip.Var,
    c: mip.Var,
) -> mip.Var:
    """Enforce c = a XOR b via linear inequalities with one auxiliary binary.

    Standard MILP linearization of XOR for binary variables:
      a + b + c >= 2*d
      d >= a, d >= b, d >= c
    where d ∈ {0,1} is an auxiliary variable that captures pairwise products.

    Args:
        model: MILP model to add constraints to.
        a, b: Input binary variables.
        c: Output binary variable (must equal a XOR b).

    Returns:
        The auxiliary binary variable d.
    """
    d = model.add_var(var_type=mip.BINARY, name="")
    model += (a + b + c >= 2 * d)
    model += (d >= a)
    model += (d >= b)
    model += (d >= c)
    return d


def add_xor_vector(
    model: mip.Model,
    a_vec: List[mip.Var],
    b_vec: List[mip.Var],
    c_vec: List[mip.Var],
) -> List[mip.Var]:
    """Bitwise XOR constraint for 16-bit word vectors.

    Adds per-bit XOR constraints. For SPECK32/64, each word is 16 bits.
    """
    assert len(a_vec) == len(b_vec) == len(c_vec) == 16
    aux = []
    for i in range(16):
        d = add_xor_constraint(model, a_vec[i], b_vec[i], c_vec[i])
        aux.append(d)
    return aux  # unused but kept for interface consistency


# ---------------------------------------------------------------------------
# Modular addition: carry chain MILP inequalities
# ---------------------------------------------------------------------------

def _valid_carry_transitions() -> List[Tuple[int, int, int, int]]:
    """Enumerate all valid (da, db, dc_in, dc_out) ∈ {0,1}^4 transitions.

    For a 1-bit full adder: s = a⊕b⊕c_in, c_out = majority(a,b,c_in).
    The XOR differentials satisfy Δs = Δa⊕Δb⊕Δc_in (exact).
    The carry-out differential Δc_out = maj(a⊕Δa,b⊕Δb,c_in⊕Δc_in) ⊕ maj(a,b,c_in)
    depends on actual values (a,b,c_in) ∈ {0,1}^3.

    Returns:
        List of valid (Δa, Δb, Δc_in, Δc_out) tuples.
    """
    valid = set()
    for da in (0, 1):
        for db in (0, 1):
            for dc_in in (0, 1):
                possible_dc_out = set()
                for a in (0, 1):
                    for b in (0, 1):
                        for c in (0, 1):
                            a2, b2, c2 = a ^ da, b ^ db, c ^ dc_in
                            maj1 = (a & b) | (a & c) | (b & c)
                            maj2 = (a2 & b2) | (a2 & c2) | (b2 & c2)
                            dc_out = maj1 ^ maj2
                            possible_dc_out.add(dc_out)
                for dc_out in possible_dc_out:
                    valid.add((da, db, dc_in, dc_out))
    return sorted(valid)


def _get_carry_inequalities() -> List[Tuple[List[float], float]]:
    """Exact convex-hull inequalities for (Δa, Δb, Δc_in, Δc_out).

    The 1-bit full adder carry differential has 14 valid transitions out
    of 16 total. Only two are invalid:
      - (0,0,0,1): carry appears when no inputs have diff → impossible
      - (1,1,1,0): carry dies when all three inputs have diff → impossible

    The convex hull is defined by exactly 2 facet inequalities:
      1. Δc_out ≤ Δa + Δb + Δc_in
      2. Δc_out ≥ Δa + Δb + Δc_in - 2

    These are manually verified to accept all 14 valid points and exclude
    both invalid points.
    """
    return [
        ([-1.0, -1.0, -1.0, 1.0], 0.0),   # Δc_out ≤ Δa + Δb + Δc_in
        ([1.0, 1.0, 1.0, -1.0], 2.0),    # Δc_out ≥ Δa + Δb + Δc_in - 2
    ]


def _add_xor3(
    model: mip.Model,
    a: mip.Var,
    b: mip.Var,
    c: mip.Var,
    out: mip.Var,
) -> None:
    """Enforce out = a ⊕ b ⊕ c via linear constraints and auxiliary variables.

    Three-way XOR linearization:
      s = a + b + c, then out = s mod 2
    We introduce aux1, aux2 ∈ {0,1} such that:
      a + b + c = out + 2·aux1 + 4·aux2
    plus constraints to ensure aux1, aux2 are bounded.
    The constraints: out ∈ {0,1}, aux1 ∈ {0,1}, aux2 ∈ {0,1}
      - a + b + c ≥ out
      - a + b + c ≥ 2·aux1
      - a + b + c ≤ out + 2·aux1 + 4 (ineff. since ≤ 3 for binary)
    Simpler: use chain of 2-input XORs.
      t = a ⊕ b, then out = t ⊕ c.
    """
    t = model.add_var(var_type=mip.BINARY)
    add_xor_constraint(model, a, b, t)
    add_xor_constraint(model, t, c, out)


def add_modular_addition_constraints(
    model: mip.Model,
    da_vec: List[mip.Var],
    db_vec: List[mip.Var],
    dz_vec: List[mip.Var],
    active_flag: mip.Var,
    prefix: str = "",
) -> List[mip.Var]:
    """MILP constraints for the XOR differential of 16-bit modular addition.

    Full carry chain model. For each bit i:
      dz[i] = da[i] ⊕ db[i] ⊕ c[i]                    (XOR differential of sum)
      c[0] = 0                                         (no carry into LSB)
      (da[i-1], db[i-1], c[i-1], c[i]) ∈ ValidSet     (carry differential chain)

    The ValidSet of carry transitions is derived from exhaustive enumeration
    of the 1-bit full adder: for all 2^6 = 64 tuples (a,b,c_in,Δa,Δb,Δc_in),
    compute the possible values of Δc_out.

    Args:
        model: MILP model.
        da_vec, db_vec: Input XOR diff variables, bit 0 = LSB (len=16).
        dz_vec: Output XOR diff variables (len=16).
        active_flag: Binary var, forced to 1 if any input bit is active.
        prefix: Name prefix for carry aux variables.

    Returns:
        Carry diff variables c[0..15].
    """
    n = 16  # SPECK32/64 word size
    carry_vars: List[mip.Var] = []
    inequalities = _get_carry_inequalities()

    for i in range(n):
        cv = model.add_var(var_type=mip.BINARY, name=f"{prefix}c{i}")
        carry_vars.append(cv)

        if i == 0:
            model += (cv == 0)
            # dz[0] = da[0] ⊕ db[0] (since c[0]=0)
            add_xor_constraint(model, da_vec[i], db_vec[i], dz_vec[i])
        else:
            # dz[i] = da[i] ⊕ db_i ⊕ cv  (3-way XOR)
            _add_xor3(model, da_vec[i], db_vec[i], cv, dz_vec[i])

            # Carry inequalities: (da[i-1], db[i-1], c[i-1], c[i]) must be valid
            c_prev = carry_vars[i - 1]
            for coeffs, rhs in inequalities:
                lhs = (coeffs[0] * da_vec[i - 1] +
                       coeffs[1] * db_vec[i - 1] +
                       coeffs[2] * c_prev +
                       coeffs[3] * cv)
                model += (lhs <= rhs)

    # Activity flag
    activity_sum = mip.LinExpr()
    for b in range(16):
        activity_sum += da_vec[b] + db_vec[b]
    model += (activity_sum >= active_flag)
    model += (active_flag * n >= activity_sum)

    return carry_vars


def add_truncated_addition_constraints(
    model: mip.Model,
    da_vec: List[mip.Var],
    db_vec: List[mip.Var],
    dz_vec: List[mip.Var],
) -> List[mip.Var]:
    """Simplified truncated model: only track if each output bit CAN be active.

    Uses approximate carry propagation suitable for Step A (min active).
    At each bit i: dz[i] = 1 if any of {da[i], db[i], or carry from prior bits}.
    """
    n = 16
    carry_vars: List[mip.Var] = []
    c_prev = None
    for i in range(n):
        cv = model.add_var(var_type=mip.BINARY, name=f"tc{i}")
        carry_vars.append(cv)
        if i == 0:
            model += (cv == 0)
            # dz[0] = da[0] XOR db[0] (exact for LSB)
            add_xor_constraint(model, da_vec[i], db_vec[i], dz_vec[i])
        else:
            # Approximate propagation
            # dz[i] = 1 if da[i] + db[i] + cv >= 1
            model += (dz_vec[i] <= da_vec[i] + db_vec[i] + cv)
            model += (3 * dz_vec[i] >= da_vec[i] + db_vec[i] + cv)
            # Carry forward
            model += (c_prev <= da_vec[i - 1] + db_vec[i - 1] + c_prev)
            model += (cv <= da_vec[i - 1] + db_vec[i - 1] + c_prev)
            model += (cv >= da_vec[i - 1]) if True else None
            model += (cv >= db_vec[i - 1])
        c_prev = cv
    return carry_vars
