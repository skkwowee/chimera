"""Which secondary tasks help predict the next gun kill? Development only.

Zero the damage label tensor or conditional reply tensor before
training. The corresponding log likelihood term is then exactly
zero. Keep the seeded initializations and minibatch order identical.
Use grovespace first-kill prices for every round forecast. Include all
three fixed checkpoints and compare to the joint model across splits.
"""

import time

import numpy as np
import pandas as pd
import torch
from grovespace16 import path as previous
from havennet16 import POINTS, SEEDS, SPLITS, one, pack, path, read
from havenscore16 import targets
from havenvalue16 import full
from history16 import OUT, development
from tidetail16 import intervals


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    d = development()[0]
    z = read()
    rows = []
    for split in SPLITS:
        inputs = pack(z, "linked", split)
        use = inputs[1].any(0)
        ids = np.flatnonzero(use)
        frame = d.iloc[z["r"][use]]
        n = len(frame)
        with np.load(previous(split)) as f:
            np.testing.assert_array_equal(f["r"], z["r"][use])
            value = f["threat_price"]
        truth = targets(z, ids)[0]
        y = frame.win.to_numpy(float)
        with np.load(path(split, "linked")) as f:
            np.testing.assert_array_equal(f["r"], z["r"][use])
            pred = {"joint": {k: f["q" + str(k)][:, 0] for k in POINTS}}
        for key in ["only", "damage", "reply"]:
            start = time.monotonic()
            t = inputs[-2].clone()
            if key != "damage":
                t[:, 1] = 0
            b = inputs[-1] if key == "reply" else torch.zeros_like(inputs[-1])
            data = (*inputs[:-2], t, b)
            runs = [one(data, "linked", s) for s in SEEDS]
            pred[key] = {k: np.stack([run[k][0][:, 0] for run in runs]).mean(0) for k in POINTS}
            print(split, key, round(time.monotonic() - start, 2), flush=True)
        for step in POINTS:
            w = {}
            side = full(truth.reshape(n, 4, 25).sum(2))
            for key, g in pred.items():
                q = g[step].astype(float)
                p = full(q.reshape(n, 4, 25).sum(2))
                w[key] = dict(
                    directed=((full(q) - full(truth)) ** 2).sum(1),
                    side=((p - side) ** 2).sum(1),
                    win=((value * p).sum(1) - y) ** 2,
                )
            for scope, keep in dict(all=np.ones(n, bool), near=z["near"][use]).items():
                checks = [
                    (a, b, k)
                    for a, b in [
                        ("only", "joint"),
                        ("only", "damage"),
                        ("only", "reply"),
                        ("damage", "joint"),
                        ("reply", "joint"),
                    ]
                    for k in w[a]
                ]
                differences = np.stack([(w[a][k] - w[b][k])[keep] for a, b, k in checks], 1)
                ci = intervals(frame.iloc[keep], np.ones(keep.sum()) / keep.sum(), differences)
                for j, (a, b, k) in enumerate(checks):
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            n=keep.sum(),
                            step=step,
                            task=k,
                            ref=a,
                            model=b,
                            base=w[a][k][keep].mean(),
                            score=w[b][k][keep].mean(),
                            gain=differences[:, j].mean(),
                            low=ci["series_low"][j],
                            high=ci["series_high"][j],
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "havenaux.csv", index=False, float_format="%.9f")
    print(table[(table.split == "strict") & (table.scope == "all") & (table.step == 200)].to_string(index=False))


if __name__ == "__main__":
    main()
