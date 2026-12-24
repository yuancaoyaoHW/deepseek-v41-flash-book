"""Recompute the teaching captures from appendices B and D. No inference or network."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def count(x):
    if type(x) is not int or x < 0:
        raise ValueError("counts must be nonnegative integers")
    return x


def duration(x):
    if type(x) not in (float, int) or not math.isfinite(x) or x <= 0:
        raise ValueError("expected a finite positive duration")
    return x


def paired(groups):
    # Each independent task is represented once. lost = only baseline passes.
    both, lost, gained, neither = [sum(count(row[k]) for row in groups)
                                   for k in ("both", "lost", "gained", "neither")]
    n = both + lost + gained + neither
    if n < 2:
        raise ValueError("too few paired observations")
    delta = (gained - lost) / n
    # Sample variance of the paired differences (-1, 0, +1) divided by n.
    se = math.sqrt(max(0, ((gained + lost) / n - delta**2) / (n - 1)))
    # Only use the normal approximation as a teaching aid, not an exact bound.
    interval = [100 * (delta + s * 1.96 * se) for s in (-1, 1)] if lost + gained >= 10 and se else None
    delivered, cost = [], []
    for i, key in enumerate(("lost", "gained")):
        if any(len(row["late"]) != 2 or len(row["cardSeconds"]) != 2 or
               count(row["late"][i]) > row["both"] + row[key] for row in groups):
            raise ValueError("late must be a subset of successful tasks in each arm")
        useful = sum(row["both"] + row[key] - row["late"][i] for row in groups)
        seconds = sum(duration(row["cardSeconds"][i]) for row in groups)
        delivered.append(useful)
        cost.append(seconds / useful if useful else None)
    return dict(n=n, passed=[both + lost, both + gained], deltaPP=delta * 100,
                discordant=lost + gained, approx95PP=interval, delivered=delivered, cost=cost)


def throughput(window):
    steps, rows, committed, width = (count(window[k]) for k in ("steps", "rows", "committed", "width"))
    seconds = duration(window["seconds"])
    if not steps or not rows or not rows <= committed <= rows * (1 + width):
        raise ValueError("expected one mandatory output per active row, no stop or truncated rows")
    return dict(stepsPerSecond=steps / seconds, batch=rows / steps, tokensPerRow=committed / rows,
                acceptedFraction=(committed - rows) / (width * rows) if width else None,
                tokensPerSecond=committed / seconds)


def analyze(data):
    groups = data["quality"]
    return dict(quality=[paired(groups)] + [paired([r]) for r in groups],
                windows=[throughput(w) for w in data["windows"]])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", nargs="?", type=Path, default=Path(__file__).parent / "examples/practice.json")
    args = cli.parse_args()
    try:
        print(json.dumps(analyze(json.loads(args.input.read_text(encoding="utf-8"))), indent=2))
    except (OSError, KeyError, ValueError, TypeError) as exc:
        cli.error(str(exc))
