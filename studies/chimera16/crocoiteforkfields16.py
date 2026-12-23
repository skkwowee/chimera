"""Which pooled facts about screened players explain path prediction?
Keep fixed board inputs and summarize by side relative to the killer."""

import numpy as np
import pandas as pd
from crocoitebondrace16 import OUT, clocks, predict, score
from crocoitefeedten16 import events
from crocoiteforknet16 import development, features, g, labels, sample


def blocks(z, s):
    x = z["x"][s, 4]
    before = z["x"][s, 1]
    i = np.arange(len(s))
    p = z["p"][s]
    slot = np.arange(10)
    live = x[:, :, 5] > 0
    team = slot // 5 == p[:, None] // 5
    seen = z["view"][s, 3].any(2)
    delta = x[:, :, :3] - before[:, :, :3]
    length = np.linalg.norm(delta, axis=2)
    gap = x[i, p, None, :3] - x[:, :, :3]
    dist = np.linalg.norm(gap, axis=2)
    along = (delta * gap).sum(2) / dist.clip(1)
    pair = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    enemy = (slot[:, None] // 5 != slot // 5) & live[:, None, :]
    friend = (~enemy) & live[:, None, :] & ~np.eye(10, dtype=bool)
    near = np.exp(-pair / 600)
    clock = (100 * z["r"][s, None].astype(np.int64) + slot) * 10**7 + z["t"][s, None]
    count = events(z)

    def collect(mask):
        def agg(values):
            a = np.stack(values, 2)
            return np.column_stack([(a * group[:, :, None]).sum(1) for group in (mask & team, mask & ~team)])

        num = agg([live])
        gear = agg([x[:, :, 5], x[:, :, 6], x[:, :, 7], x[:, :, 8].clip(0, 30), x[:, :, 14] > 0])
        close = agg([np.exp(-dist / 600), (near * enemy).max(2), (near * enemy).sum(2), (near * friend).max(2)])
        motion = agg([length, along, along * np.exp(-dist / 600), length * (near * enemy).max(2)])
        cue = agg([count(k, -16, 0, clock) for k in ("step", "shot", "give", "take")])
        return num, gear, close, motion, cue

    return collect(live & ~seen), collect(live & seen)


def main():
    z = sample()
    d = development()[0]
    a = labels(z, 256)
    s = a["s"]
    plan = clocks(z, s)
    y = np.eye(8)[a["path"]]
    base = features(z, s)("full")
    (n, gear, close, motion, cue), visible = blocks(z, s)
    bank = dict(
        board=base,
        number=np.c_[base, n],
        gear=np.c_[base, n, gear],
        space=np.c_[base, n, close],
        move=np.c_[base, n, close, motion],
        cue=np.c_[base, n, cue],
        all=np.c_[base, n, gear, close, motion, cue],
        visible=np.column_stack([base, *visible]),
    )
    rows = []
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        loss = {}
        for name, x in bank.items():
            if split != "strict" and name in ("cue", "visible", "gear"):
                continue
            v = predict(x, y, (tr[:, s], te[:, s]))
            loss[name] = np.c_[((v - y) ** 2).sum(1), (v[:, 3:7].sum(1) - y[:, 3:7].sum(1)) ** 2]
        score(rows, d, plan, split, "fields", loss, ["sum", "two"], "space")
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteforkfields.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
