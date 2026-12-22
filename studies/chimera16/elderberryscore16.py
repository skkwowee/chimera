"""Elderberry. Clock-weighted posture and fate loss for all live actors.

Opposing gun kills with a live killer, a surviving opponent and play
continuing at the kill. Average player losses within each pause. Actors
other than the original killer are the primary panel. Includes nulls.
Fate 0 neither, 1 gun kill and alive, 2 death only, 3 kill and death,
4 no active pose at half a second. A turn is at least 15 degrees by
the half second. Translation is measured in the actor's original axes.
Primary strict full loss vs Parallel. Fixed-forecast series intervals.
"""

import numpy as np
import pandas as pd
from cedarview16 import first
from elderberrynet16 import MAIN, OUT, SPLITS, TEST, load, path
from history16 import development
from rotateroute16 import bootstrap


def read(z, s, key, dest=path):
    with np.load(dest(s, key)) as f:
        i = f["idx"]
        np.testing.assert_array_equal(i, np.flatnonzero(z["active"] & z["test"][s].any(0)))
        np.testing.assert_array_equal(z["kills"][i], f["kills"])
        p = f["pred"].astype(float)
    q = p[:, :720].reshape(-1, 10, 72)
    joint = q[:, :, :60].reshape(-1, 10, 3, 5, 4)
    return i, dict(
        joint=joint,
        act=joint.sum(4),
        turn=joint.sum((3, 4)),
        move=joint.sum((2, 4)),
        state=joint.sum((2, 3)),
        aim=q[:, :, 60:66],
        first=q[:, :, 66:69],
        hp=q[:, :, 69],
        frag=q[:, :, 70],
        lost=q[:, :, 71],
        win=p[:, 720],
        extra=p[:, 721:],
    )


def brier(q, y, null=True):
    x = q.reshape(*y.shape, -1)
    if null:
        x = np.concatenate([x, 1 - x.sum(-1, keepdims=True)], -1)
    return 1 + (x * x).sum(-1) - 2 * np.take_along_axis(x, y[..., None], axis=2).squeeze(2)


def grade(z, v, i, p):
    a = v["action"][i]
    fate = v["state"][i]
    name = np.where(a < 15, 4 * a + fate, 60)
    y = fate == 1
    return dict(
        full=brier(p["joint"], name),
        act=brier(p["act"], a),
        turn=brier(p["turn"], a // 5),
        move=brier(p["move"], np.where(a < 15, a % 5, 5)),
        fate=brier(p["state"], fate),
        aim=brier(p["aim"], v["aim"][i], False),
        next=brier(p["first"], v["first"][i], False),
        convert=(p["state"][:, :, 1] - y) ** 2,
        tradeoff=(p["state"][:, :, 3] - (fate == 3)) ** 2,
        turn_convert=(p["joint"][:, :, 1:, :, 1].sum((2, 3)) - (y & (a >= 5))) ** 2,
        die=(p["lost"] - (z["lost"][i] <= 128)) ** 2,
        kill=(p["frag"] - (z["frag"][i] <= 128)) ** 2,
        win=np.broadcast_to(((p["win"] - z["frame"].win.to_numpy()[i]) ** 2)[:, None], a.shape),
    )


def panels(d, z, i):
    r = z["r"][i]
    b = np.arange(len(i))
    e = first(r, z["tick"][i], -i)
    live = z["live"][i]
    self = np.arange(10) == z["i"][i, None]
    other = live & ~self
    assert other.any(1).all()
    for name, mask, idx in [
        ("other", other, b),
        ("killer", self, b),
        ("first", other, e),
        ("victim", live & (np.arange(10) // 5 == z["j"][i, None] // 5), b),
    ]:
        w = mask[idx] / mask[idx].sum(-1, keepdims=True)
        yield name, idx, w, bootstrap(d, r[idx])


def compare(s, key, a, q, groups, rows, focus):
    for scope, k, w, stat in groups:
        for task, val in a.items():
            if scope != "other" and task not in focus:
                continue
            base = (q[task][k] * w).sum(1)
            loss = (val[k] * w).sum(1)
            rows.append(
                dict(
                    split=s,
                    scope=scope,
                    task=task,
                    ref=key,
                    n=len(k),
                    actors=int((w > 0).sum()),
                    base=base.mean(),
                    score=loss.mean(),
                    **stat(base - loss),
                )
            )
            if scope == "other" and task == focus[0]:
                print(s, key, task, base.mean(), loss.mean(), rows[-1]["low"], rows[-1]["high"], flush=True)


def main():
    d = development()[0]
    z, v = load()
    rows = []
    for s in SPLITS:
        i, p = read(z, s, "relative")
        groups = list(panels(d, z, i))
        a = grade(z, v, i, p)
        for key in MAIN[1:] + (TEST if s == "strict" else ()):
            q = grade(z, v, i, read(z, s, key)[1])
            compare(s, key, a, q, groups, rows, ("full", "act", "turn", "move", "fate", "aim", "convert"))
    pd.DataFrame(rows).to_csv(OUT / "elderberryscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
