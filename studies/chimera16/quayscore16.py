"""Prospective site progress at five seconds and transfer to a 15s forecast.

'Idle' excludes any active C4 zone input at pause. 'Undrawn' excludes
any player with C4 selected. Neither uses any future filter. Actor heads
forecast sampled input and interruption proxies independently. Average
their Brier per living T. A gap requires the first active run to break,
without a completed plant or round end nearby, while the actor lives.
The classic and Pine models have different last two auxiliary labels.

Pair the two Quay networks with the two Oak networks as a probability
average before applying the same weight as Pinescore pair. Transfer
the difference in win odds from Pine to Quayearly's adjusted estimates.
'Fixed' replaces only resolution, keeping the previous winner estimate
within feasibility bounds. Intervals resample series at fixed forecasts.
Exploratory overlapping development panels. No independent confirmation.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from larchearly16 import LINK, WIN, joint
from oakmix16 import reconcile
from oaknet16 import read
from pinenet16 import path as older
from pinescore16 import add, compare, loss
from quaygrid16 import FILE
from quaynet16 import MAIN, SPLITS, TEST, path


def run(z, d, a, split, rows):
    use = z[split + "_test"].any(0)
    r = z["r"][use]
    live = z["live"][use]
    truth = np.eye(6)[z["target"][use]]
    frame = d.iloc[r].reset_index(drop=True)
    present = z["known"][use]
    site = np.eye(7)[z["site"][use]]
    first = a["candidate"][use]
    gap = (a["who"][use, None] == np.arange(10)) & a["released"][use, None]
    laws = {}
    book = {}
    for k in MAIN + (TEST if split == "strict" else ()) + ("pine", "oldround"):
        name = older(split, "joint" if k == "pine" else "round") if k in ("pine", "oldround") else path(split, k)
        with np.load(name) as f:
            np.testing.assert_array_equal(f["r"], r)
            direct = f["direct"].astype(float)
            if k == "pure":
                book[k] = loss(direct, truth)
                continue
            laws[k] = f["chain"].astype(float).sum(1)
            laws["direct_" + k] = direct
            estimate = f["cross"].astype(float)
            actor = f["actor"].astype(float)
        q = estimate.sum(1)
        book[k] = loss(laws[k], truth)
        book["direct_" + k] = loss(direct, truth)
        book[k].update(
            site=np.square(q - site).sum(1),
            plant5=(q[:, 4] - site[:, 4]) ** 2,
            fight=np.square(estimate.sum(2) - np.eye(5)[z["fight"][use]]).sum(1),
        )
        for j, task, target in [
            (0, "near", z["aux"][use, :, 0]),
            (1, "death", z["aux"][use, :, 1]),
            (2, "input", first),
            (3, "gap", gap),
        ]:
            valid = live.copy()
            if j > 1:
                if k in ("classic", "pine", "oldround"):
                    continue
                valid[:, 5:] = False
            book[k][task] = ((actor[:, :, j] - target) ** 2 * valid).sum(1) / valid.sum(1)
    for task in book["joint"]:
        scores = {k: v[task] for k, v in book.items() if task in v}
        tests = [(k, "joint") for k in ("pine", "round", *TEST) if k in scores]
        if task in book["pure"]:
            tests.extend([("pure", "joint"), ("direct_joint", "joint")])
        scope = {"network": present if task in ("site", "near") else r >= 0}
        if task in ("site", "plant5", "input", "gap", "win", "resolution"):
            scope.update(idle=scope["network"] & ~a["active"][use], undrawn=scope["network"] & ~a["drawn"][use])
        for tag, k in scope.items():
            compare(rows, split, "review", tag, task, frame, scores, tests, k)
    fresh = (laws["joint"] + laws["round"]) * 0.5
    old = (laws["pine"] + laws["oldround"]) * 0.5
    for policy in ("clock", "review"):
        with np.load(OUT / f"oakearly-{split}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            baseline = f["both"]
        with np.load(OUT / f"pinescore-{split}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            p = f["pair_half_full"]
        with np.load(OUT / f"quayearly-{split}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            prior = f["phase_full"]
        with (
            np.load(OUT / f"oaknet-{split}-joint-local.npz") as f,
            np.load(OUT / f"oaknet-{split}-round-local.npz") as g,
        ):
            np.testing.assert_array_equal(r, f["r"])
            np.testing.assert_array_equal(r, g["r"])
            oak = (f["chain"].astype(float) + g["chain"].astype(float)).sum(1) * 0.5
        before = reconcile(baseline, 0.5 * (oak + old))
        net = reconcile(baseline, 0.5 * (oak + fresh))
        pair = 0.5 * (net + before)
        bank = dict(
            pine=p, prior=prior, new=net, mix=pair, shift=add(net, before, prior), small=add(pair, before, prior)
        )
        for k, v in (("fixed", net), ("half", pair)):
            flow = v @ LINK
            prob = v[:, [1, 3]] / flow[:, :2].clip(min=1e-10)
            bank[k] = joint(flow, prob, prior @ WIN)
        for v in bank.values():
            assert v.min() >= -1e-7 and v[z["left"][use] <= 15, :2].max() < 1e-7
            np.testing.assert_allclose(v.sum(1), 1.0, atol=2e-6)
        np.savez(OUT / f"quayscore-{split}-{policy}-local.npz", r=r, **bank)
        metrics = {k: loss(v, truth) for k, v in bank.items()}
        for task in metrics["pine"]:
            scores = {k: v[task] for k, v in metrics.items()}
            tests = [("pine", k) for k in ("new", "mix", "shift", "small", "fixed", "half")]
            tests.extend([("prior", k) for k in ("shift", "small", "fixed", "half")])
            for tag, mask in [("all", r >= 0), ("before", ~a["drawn"][use])]:
                compare(rows, split, policy, tag, task, frame, scores, tests, mask)


def main():
    d = development()[0]
    z = read()
    rows = []
    with np.load(FILE) as f:
        a = dict(f)
    np.testing.assert_array_equal(z["r"], a["r"])
    for split in SPLITS:
        run(z, d, a, split, rows)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "quayscore.csv", index=False, float_format="%.10f")
    print(
        t.query(
            "split=='strict' and policy=='review' and ref=='pine' and model in ['joint','fixed'] "
            "and task in ['site','plant5','win','resolution']"
        )
        .iloc[:, :14]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
