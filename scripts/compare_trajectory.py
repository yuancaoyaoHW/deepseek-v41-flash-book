"""19E. Compare selected-token log probabilities along a fixed trajectory.

Usage: python3 scripts/compare_trajectory.py scripts/examples/trajectory.json --atol .005
The budget applies ONLY to the matched-state R -> M comparison.
"""
import argparse
from decimal import Decimal
import json
import math
from pathlib import Path

ROLES = ("R", "M", "F", "C")
KEYS = ("sample", "input_id", "tokenizer", "score", "positions", "tokens", "mask", "routes")
ARRAYS = ("positions", "tokens", "mask", "routes", "versions", "state", "logp")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(data, atol):
    require(math.isfinite(atol) and atol >= 0, "invalid tolerance")
    r, m, f, c = (data[key] for key in ROLES)
    n = len(r["tokens"])
    require(n > 0, "empty trajectory")
    for role in ROLES:
        row = data[role]
        for key in ARRAYS:
            require(isinstance(row[key], list) and len(row[key]) == n, f"{role}: length {key}")
        for key in KEYS:
            require(row[key] == r[key], f"{role}: mismatch {key}")
        for key in ("sample", "input_id", "tokenizer", "score"):
            require(isinstance(row[key], str) and row[key], f"{role}: missing {key}")
        for key in ("routes", "versions", "state"):
            require(all(isinstance(x, str) and x for x in row[key]), f"{role}: missing {key}")
        for key in ("tokens", "positions"):
            require(all(type(v) is int and v >= 0 for v in row[key]), f"{role}: invalid {key}")
        require(all(type(x) is int and x in (0, 1) for x in row["mask"]), f"{role}: invalid mask")
        require(all(type(x) in (int, float) and math.isfinite(x) and x <= 0 for x in row["logp"]),
                f"{role}: invalid logp or support mismatch")
    require(all(b == a + 1 for a, b in zip(r["positions"], r["positions"][1:])), "position gap")
    require(r["versions"] == m["versions"] == f["versions"], "wrong source checkpoints")
    require(m["state"] == r["state"], "M must match R state")
    require(len(set(c["versions"])) == 1, "C must use one current checkpoint")
    for row in (f, c):
        require(all(s == "fresh:" + v for s, v in zip(row["state"], row["versions"])),
                "F and C must recompute the prefix")
    active = [i for i, bit in enumerate(r["mask"]) if bit]
    require(active, "empty supervision")
    result = {"total": n, "active": len(active)}
    for a, b in ("RM", "MF", "FC", "RC"):
        delta = [data[b]["logp"][i] - data[a]["logp"][i] for i in active]
        ordered = sorted(map(abs, delta))
        result[a+b] = {
            "mean_abs": sum(ordered) / len(active),
            "p95_abs": ordered[math.ceil(.95 * len(active))-1],
            "max_abs": max(ordered),
            "mean_signed": sum(delta) / len(active),
        }
    # Equality at a posted decimal budget (e.g. 0.701 - 0.700 = 0.001) passes.
    budget = Decimal(str(atol))
    bad = [r["positions"][i] for i in active
           if abs(Decimal(str(m["logp"][i])) - Decimal(str(r["logp"][i]))) > budget]
    result["matched"] = {"atol": atol, "exceeded": len(bad), "first_position": bad[0] if bad else None}
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("capture", type=Path)
    cli.add_argument("--atol", required=True, type=float, help="absolute log probability budget in nats")
    args = cli.parse_args()
    try:
        result = compare(json.loads(args.capture.read_text(encoding="utf-8")), args.atol)
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        cli.error(f"incomparable captures: {exc}")
    print(json.dumps(result, indent=2))
    raise SystemExit(1 if result["matched"]["exceeded"] else 0)
