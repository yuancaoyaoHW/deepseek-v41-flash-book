"""Offline arithmetic for chapters 15B and 15C. No model or network required."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POINTS = json.loads((ROOT / "sources/pareto.json").read_text(encoding="utf-8"))
PLATFORMS = ("sm100", "ascend")


def residuals():
    """Self-consistency of the independently digitized axes, relative to y."""
    for key in PLATFORMS:
        for batch, ms, y in POINTS[key]["prefill"]:
            yield key, "prefill", batch, abs(batch * 1000 / ms / y - 1)
        for batch, speed, y in POINTS[key]["decode"]:
            yield key, "decode", batch, abs(speed * batch / y - 1)
    for batch, x8, y8, x64, y64 in POINTS["wide"]:
        for key, speed, y in (("EP8", x8, y8), ("EP64", x64, y64)):
            yield key, "wide", batch, abs(speed * batch / y - 1)


def select(platform, speed, max_ms=math.inf, batch=None):
    data = POINTS[platform]
    p = max((r for r in data["prefill"] if r[1] <= max_ms), key=lambda r: r[2], default=None)
    d = max((r for r in data["decode"] if r[1] >= speed and (batch is None or r[0] == batch)),
            key=lambda r: r[2], default=None)
    return p, d


def plan(platform, speed, output_rate, ratio, hit, utilization, max_ms=math.inf, batch=None):
    if not (0 <= hit <= 1 and 0 < utilization <= 1 and ratio >= 0 and output_rate > 0):
        raise ValueError("invalid workload or utilization")
    p, d = select(platform, speed, max_ms, batch)
    if not p or not d:
        return None
    gp, gd = POINTS[platform]["pGroup"], POINTS["assumptions"]["dGroup"]
    wp = output_rate * ratio * (1 - hit) / p[2]
    wd = output_rate / d[2]
    return dict(p_batch=p[0], d_batch=d[0], continuous=wp / wd,
                p_cards=gp * math.ceil(wp / (utilization * gp)),
                d_cards=gd * math.ceil(wd / (utilization * gd)))


def positive(value, name, *, zero=False, integer=False):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or value < 0 or (not zero and not value) or (integer and type(value) is not int)):
        raise ValueError(f"invalid {name}: {value!r}")
    return value


def sweep(row, acceptance):
    """Read one JSONL line. Never replace a failed point with another run."""
    cp = positive(row["cp"], "cp", integer=True)
    out = {}
    if "prefill_window_steps" in row:
        n = positive(row["prefill_window_steps"], "prefill steps", integer=True)
        secs = positive(row["prefill_window_seconds"], "prefill time")
        tokens = positive(row["prefill_window_tokens"], "prefill tokens", integer=True)
        out.update(p_step_ms=secs / n * 1000, p_tokens_s_device=tokens / secs / cp)
    if "decode_avg_sps" in row:
        if row.get("mtp_varlen") is not False:
            raise ValueError("fixed-nextn conversion requires mtp_varlen=false")
        if not 0 <= acceptance <= 1:
            raise ValueError("acceptance must be a fraction in [0,1]")
        sps = positive(row["decode_avg_sps"], "SPS")
        batch = positive(row["decode_num_requests"], "decode batch", integer=True)
        drafts = positive(row["nextn"], "nextn", zero=True, integer=True)
        speed = sps * (1 + drafts * acceptance)
        out.update(step_ms=1000 / sps, full_acceptance=sps * (1 + drafts) * batch / cp,
                   user_tokens_s=speed, d_tokens_s_device=speed * batch / cp)
    if not out:
        raise ValueError("no complete measurement window")
    return out


def percentiles(values):
    if not values:
        return None
    ordered = sorted(values)
    return {f"p{p}": ordered[math.ceil(p * len(values) / 100) - 1] for p in (50, 95, 99)}


def serve(rows, window_ms, ttft_limit, gap_limit):
    """Closed sample in [0, window_ms]. Events are [arrival_ms, new_token_count]."""
    seconds = positive(window_ms, "window") / 1000
    positive(ttft_limit, "TTFT limit", zero=True)
    positive(gap_limit, "gap limit", zero=True)
    ids, firsts, gaps, tpot, e2e = set(), [], [], [], []
    good_requests = good_tokens = tokens = timeouts = 0
    for row in rows:
        if row["id"] in ids:
            raise ValueError("duplicate request ID")
        ids.add(row["id"])
        start = positive(row["start_ms"], "start", zero=True)
        end = positive(row["end_ms"], "end", zero=True)
        if not start <= end <= window_ms:
            raise ValueError("request outside observation window")
        times, count = [], 0
        for t, delta in row["events"]:
            positive(t, "event time", zero=True)
            if not (times[-1] if times else start) <= t <= end:
                raise ValueError("event out of order or outside request")
            times.append(t)
            count += positive(delta, "token delta", integer=True)
        if row["status"] not in ("ok", "timeout", "error"):
            raise ValueError("unknown request status")
        if row["status"] != "ok":
            timeouts += row["status"] == "timeout"
            continue
        if not times:
            raise ValueError("no content for successful request")
        ttft = times[0] - start
        intervals = [b - a for a, b in zip(times, times[1:])]
        firsts.append(ttft)
        e2e.append(end - start)
        gaps.extend(intervals)
        if count > 1:
            tpot.append((end - times[0]) / (count - 1))
        tokens += count
        if ttft <= ttft_limit and max(intervals, default=0) <= gap_limit:
            good_requests += 1
            good_tokens += count
    if not ids:
        raise ValueError("no requests")
    return dict(arrivals=len(ids), success=len(firsts), timeouts=timeouts,
                errors=len(ids) - len(firsts) - timeouts, success_tokens_s=tokens / seconds,
                good_requests_s=good_requests / seconds, good_tokens_s=good_tokens / seconds,
                ttft_ms=percentiles(firsts), itl_ms=percentiles(gaps),
                tpot_ms=percentiles(tpot), e2e_ms=percentiles(e2e))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    commands.add_parser("points")
    stream = commands.add_parser("serve")
    stream.add_argument("file", type=Path)
    for arg in ("window-ms", "ttft", "gap"):
        stream.add_argument("--" + arg, type=float, required=True)
    scan = commands.add_parser("sweep")
    scan.add_argument("file", type=Path)
    scan.add_argument("--acceptance", type=float, required=True)
    opt = parser.parse_args()
    if opt.cmd == "points":
        r = list(residuals())
        print(f"{len(r)} digitized points. Largest y-relative difference: {max(a[3] for a in r):.2%}")
        for hw in PLATFORMS:
            print(hw, plan(hw, 200, 51200, 256, .9375, .8))
        return
    rows = [json.loads(line) for line in opt.file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        parser.error("empty input")
    if opt.cmd == "serve":
        print(json.dumps(serve(rows, opt.window_ms, opt.ttft, opt.gap), indent=2))
    else:
        for n, row in enumerate(rows, 1):
            print(json.dumps(dict(record=n, **sweep(row, opt.acceptance))))


if __name__ == "__main__":
    main()
