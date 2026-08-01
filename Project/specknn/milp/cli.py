#!/usr/bin/env python3
"""CLI for MILP-based automated differential search on SPECK32/64.

EDUCATIONAL ONLY — NOT FOR PRODUCTION USE.

Usage:
  python -m specknn.milp.cli search --rounds 5 --free   # free input search
  python -m specknn.milp.cli search --rounds 3 --input 0x0040,0x0000   # fixed input
  python -m specknn.milp.cli search-multi --max-rounds 8 --top-k 3   # full scan
  python -m specknn.milp.cli verify --input 0x0040,0x0000 --rounds 3 --n-pairs 1000000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from specknn.milp.speck_model import (
    search_fixed, search_free, print_path, WORD_BITS,
)
from specknn.milp.ddt import compute_path_log2_probability
from specknn.milp.verify import verify_differential


def parse_hex(s: str):
    return int(s, 16)


def cmd_search(args):
    if args.free:
        print(f"\n  MILP Search: {args.rounds} rounds, FREE input diff")
        t0 = time.time()
        path, status = search_free(args.rounds, timeout=args.timeout)
        elapsed = time.time() - t0
    else:
        dx, dy = args.input
        print(f"\n  MILP Search: {args.rounds} rounds, fixed ΔP = (0x{dx:04x}, 0x{dy:04x})")
        t0 = time.time()
        path, status = search_fixed(args.rounds, dx, dy, timeout=args.timeout)
        elapsed = time.time() - t0

    print(f"  Status: {status.name}  Time: {elapsed:.1f}s")

    if path:
        print_path(args.rounds, path)
        lp, per = compute_path_log2_probability(path, args.rounds)
        print(f"\n  Total log2(probability) = {lp:.2f}")
        print(f"  Total probability       = {2**lp:.6e}" if lp > -1e9 else "  Probability = 0")
        for r, lpr in enumerate(per):
            print(f"    Round {r}: log2(p) = {lpr:.2f}")

        if args.out:
            data = {
                "rounds": args.rounds,
                "input_diff": [path[0][0], path[0][1]],
                "path": [[p[0], p[1]] for p in path],
                "log2_probability": lp,
                "per_round_log2": per,
                "status": status.name,
                "solve_time_s": elapsed,
            }
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with out_p.open("w") as f:
                json.dump(data, f, indent=2)
            print(f"\n  Saved to {out_p}")


def cmd_search_multi(args):
    """Search multiple round counts and report."""
    results = []
    for r in range(1, args.max_rounds + 1):
        print(f"\n  {'='*50}")
        print(f"  Searching {r} rounds...")
        print(f"  {'='*50}")

        if args.free:
            path, status = search_free(r, timeout=args.timeout)
        else:
            path, status = search_fixed(r, args.input[0], args.input[1], timeout=args.timeout)

        if path:
            lp, per = compute_path_log2_probability(path, r)
            results.append({
                "rounds": r,
                "input_diff": [path[0][0], path[0][1]],
                "input_diff_hex": (f"0x{path[0][0]:04x}", f"0x{path[0][1]:04x}"),
                "path": [[p[0], p[1]] for p in path],
                "log2_prob": lp,
                "probability": 2**lp if lp > -1e9 else 0,
                "per_round_log2": per,
                "feasible": lp > float("-inf"),
            })
            print(f"  Feasible: YES  log2(p)={lp:.2f}")
        else:
            results.append({
                "rounds": r, "feasible": False, "status": status.name,
            })
            print(f"  Feasible: NO  status={status.name}")
            if not args.keep_going:
                print(f"  Stopping at round {r} (earliest infeasible). Use --keep-going to continue.")
                break

    # Summary
    print(f"\n\n  {'='*60}")
    print(f"  SUMMARY — Differential Path Search")
    print(f"  {'='*60}")
    for res in results:
        if res.get("feasible"):
            print(f"  {res['rounds']:2d}r:  log2(p)={res['log2_prob']:6.2f}  "
                  f"ΔP=({res['input_diff_hex'][0]}, {res['input_diff_hex'][1]})")
        else:
            print(f"  {res['rounds']:2d}r:  INFEASIBLE")

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w") as f:
            json.dump(results, f, indent=2)
        print(f"\n  Results saved to {out_p}")


def cmd_verify(args):
    print(f"\n  Experimental verification: ΔP = (0x{args.input[0]:04x}, 0x{args.input[1]:04x})")
    for r in range(1, args.rounds + 1):
        t0 = time.time()
        result = verify_differential(
            input_diff=args.input,
            expected_output_diff=(0, 0),
            rounds=r,
            n_pairs=args.n_pairs,
            seed=args.seed + r,
        )
        elapsed = time.time() - t0
        print(f"    Rounds {r}: n_pairs={result['n_pairs_tested']:,} "
              f"matches={result['matches']:,} "
              f"p_obs={result['observed_probability']:.6e} "
              f"time={elapsed:.1f}s")


def main():
    ap = argparse.ArgumentParser(
        description="MILP automated differential search for SPECK32/64"
    )
    sub = ap.add_subparsers(dest="cmd")

    # search
    ps = sub.add_parser("search", help="Single-round-count search")
    ps.add_argument("--rounds", type=int, required=True)
    ps.add_argument("--free", action="store_true", help="Free input diff search")
    ps.add_argument("--input", type=str, default="",
                    help="Fixed input diff: 0xHHHH,0xHHHH")
    ps.add_argument("--timeout", type=float, default=120.0)
    ps.add_argument("--out", type=str, default="")
    ps.set_defaults(func=lambda a: cmd_search(_parse_search_args(a)))

    # search-multi
    pm = sub.add_parser("search-multi", help="Multi-round scan")
    pm.add_argument("--max-rounds", type=int, required=True)
    pm.add_argument("--free", action="store_true")
    pm.add_argument("--input", type=str, default="0x0040,0x0000",
                    help="Fixed input diff (if not --free)")
    pm.add_argument("--timeout", type=float, default=120.0)
    pm.add_argument("--keep-going", action="store_true",
                    help="Continue after infeasible round")
    pm.add_argument("--out", type=str, default="")
    pm.set_defaults(func=lambda a: cmd_search_multi(a))

    # verify
    pv = sub.add_parser("verify", help="Experimental verification")
    pv.add_argument("--input", type=str, required=True,
                    help="Input diff: 0xHHHH,0xHHHH")
    pv.add_argument("--rounds", type=int, required=True)
    pv.add_argument("--n-pairs", type=int, default=500000)
    pv.add_argument("--seed", type=int, default=42)
    pv.set_defaults(func=lambda a: cmd_verify(_parse_verify_args(a)))

    args = ap.parse_args()
    if args.cmd is None:
        ap.print_help()
    else:
        args.func(args)


def _parse_search_args(a):
    a.free = a.free or not a.input
    if a.input and not a.free:
        parts = a.input.split(",")
        if len(parts) != 2:
            print("ERROR: --input format: 0xHHHH,0xHHHH")
            sys.exit(1)
        a.input = (parse_hex(parts[0]), parse_hex(parts[1]))
    return a


def _parse_verify_args(a):
    parts = a.input.split(",")
    a.input = (parse_hex(parts[0]), parse_hex(parts[1]))
    return a


if __name__ == "__main__":
    main()
