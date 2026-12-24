"""CPU-only counterexamples for chapters 19B, 19D and 19E, using tiny scalar models.
No upstream model, GPU, inference or services. See --help for the four-record export.
"""
import argparse
import json
import math
from pathlib import Path

from compare_trajectory import compare


def shared_gradient():
    """A value z and parameter w are each read by two branches in the second stage."""
    w, x0, y0, x1 = 1.5, 2., 6., -1.

    def loss(theta):
        z = theta * x0
        return 0.5 * ((theta + 1) * z - y0) ** 2

    h = 1e-5
    numerical = (loss(w + h) - loss(w - h)) / (2 * h)
    z0, z1 = w * x0, w * x1
    residual = w * z0 + z0 - y0
    through_source = residual * (w + 1) * x0
    local_shadow = residual * z0
    correct = through_source + local_shadow
    # m1 reused the buffer holding m0's activation before the deferred gradient ran.
    corrupt = through_source + residual * z1
    assert math.isclose(correct, numerical, abs_tol=1e-7)
    assert (loss(w), correct, corrupt) == (1.125, 12., 5.25)
    print(f"m0 loss={loss(w)}  finite difference={numerical:.6f}")
    print(f"owner={through_source}  shadow={local_shadow}  sum={correct}  buffer overwritten={corrupt}")


def sample_logp(state, target):
    """Log probability of the recorded binary action, using log sigmoid."""
    margin = state if target else -state
    return -math.log1p(math.exp(-margin))


def reference_logp(state, target):
    """Equivalent two-logit softmax in another form."""
    return (state if target else 0.) - math.log(1. + math.exp(state))


def advance(state, previous, weight):
    return state / 2 + weight * (2 * previous - 1)


def interrupted_trace(boundary=3):
    # Positions 1..3 were generated with v40, then the model was updated.
    targets = [1, 1, 1, 0, 1, 0]
    versions = ["v40"] * boundary + ["v41"] * (len(targets)-boundary)
    weights = {"v40": 0.5, "v41": 0.75, "v42": 1.}
    inputs = [1] + targets[:-1]
    rows = {}
    for role in "RMFC":
        measured = versions if role != "C" else ["v42"] * len(targets)
        history, logp = [], []
        state = 0.
        for i, (version, target) in enumerate(zip(measured, targets)):
            if role == "R":
                # A paused rollout retains its actual prefix state.
                state = advance(state, inputs[i], weights[version])
            else:
                # Independent replay: M reconstructs the exact version schedule,
                # F and C recompute every prior position under one version.
                state = 0.
                for j in range(i+1):
                    replay_version = versions[j] if role == "M" else version
                    state = advance(state, inputs[j], weights[replay_version])
            mixed = role in ("R", "M") and versions[0] != version
            history.append("mixed:v40+v41" if mixed else "fresh:" + version)
            score = sample_logp if role == "R" else reference_logp
            logp.append(score(state, target))
        rows[role] = dict(sample="binary-6", input_id="start-token-1", tokenizer="binary", score="raw-ln",
                          positions=list(range(1, 7)), tokens=targets, mask=[0, 0, 0, 1, 1, 1],
                          routes=["dense"] * len(targets), versions=measured, state=history, logp=logp)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="create a new JSON capture for compare_trajectory.py")
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    shared_gradient()
    control = compare(interrupted_trace(boundary=0), 1e-12)
    assert control["MF"]["max_abs"] == 0
    rows = interrupted_trace()
    report = compare(rows, 1e-12)
    assert not report["matched"]["exceeded"]
    assert report["MF"]["max_abs"] > 0
    print("position       R          M          F          C")
    for i in range(6):
        print(f"{i+1:5}", *(f"{rows[k]['logp'][i]:10.6f}" for k in "RMFC"))
    print("max |M-R|", report["RM"]["max_abs"], "max |F-M|", report["MF"]["max_abs"])
    if args.export:
        with args.export.open("x", encoding="utf-8") as dest:
            json.dump(rows, dest, indent=2)
            dest.write("\n")


if __name__ == "__main__":
    main()
