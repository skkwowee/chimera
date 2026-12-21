"""Is formation informative before anyone is on screen or shooting?

Strict preplant development clocks. Quiet requires no recorded gunfire,
HP decline or possible opposing screen presence by either team across
the last second. The step stratum uses possible in-range opponent steps
for any survivor. The forecast target is a unique first opposing gun
kill between ticks 64 and 320. Earlier kills are misses. Lead is to a
kill, not necessarily the first shot. Spectator estimates only.

Combine the relative late-game slope adjustment from Shoalearly with
the timing-only replacement. Compare prospective joint forecasts to
Reed short. Keep all late-round and calibration choices exploratory.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from islegrid16 import FILE
from larchearly16 import LINK, WIN, joint
from leanwarn16 import bounds
from oaknet16 import read
from pinescore16 import compare, loss
from shoalnet16 import SPLITS, path


def score(rows, z, d, s):
    take = z[s + "_test"].any(0)
    r = z["r"][take]
    frame = d.iloc[r].reset_index(drop=True)
    y = np.eye(6)[z["target"][take]]
    for rule in ["clock", "review"]:

        def get(name, keys, rule=rule):
            with np.load(OUT / f"{name}-{s}-{rule}-local.npz") as f:
                np.testing.assert_array_equal(f["r"], r)
                return {k: f[k] for k in keys}

        previous = get("reedscore", ["short"])["short"]
        timing = get("shoalscore", ["mix_time_team"])["mix_time_team"]
        cal = get("shoalearly", ["step2", "inverse", "pair", "order"])
        flow = timing @ LINK
        conditional = timing[:, [1, 3]] / flow[:, :2].clip(min=1e-10)
        bank = {"reed": previous, "timing": timing}
        for k, p in cal.items():
            bank[k] = joint(flow, conditional, p @ WIN)
        bank["hold"] = joint(flow, conditional, previous @ WIN)
        for p in bank.values():
            np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-6)
            assert p.min() > -1e-7
        np.savez(OUT / f"shoalwatch-{s}-{rule}-local.npz", r=r, **bank)
        errors = {k: loss(v, y) for k, v in bank.items()}
        for target in ("resolution", "win", "joint"):
            values = {k: v[target] for k, v in errors.items()}
            pairs = [("reed", k) for k in bank if k != "reed"] + [("timing", "step2")]
            compare(rows, s, rule, "all", target, frame, values, pairs, r >= 0)


def quiet(rows, z, d, h):
    r = z["r"]
    frame = d.iloc[r].reset_index(drop=True)
    groups = z["group"]
    with np.load(FILE) as f:
        np.testing.assert_array_equal(r, f["r"])
        lag = f["delay"][:, 0]
        assert ((lag == 999) == (z["code"] == 0)).all()
    with np.load(OUT / "pastview-local.npz") as f:
        seen = f["possible"][r, -2:]
    with np.load(OUT / "fireclock-local.npz") as f:
        fire = f["counts"][r, -2:].any((1, 2))
    opp = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    quiet = ~(fire | (seen & opp).any((1, 2, 3)) | (h[r, -3, :, 5] > h[r, -1, :, 5]).any(1))
    step = z["action"][:, :, :2].any((1, 2))
    late = (lag >= 64) & (lag <= 320)
    pred = {}
    for key in ["blank", "path", "team", "full", "lag", "peer", "shape", "direct", "equal"]:
        with np.load(path("strict", key)) as f:
            np.testing.assert_array_equal(r, f["r"])
            pred[key] = f["p260"][:, 2:].astype(float).sum((1, 2))
    loss = {k: (v - late) ** 2 for k, v in pred.items()}
    pairs = [(k, "team") for k in pred if k != "team"] + [("blank", "path"), ("path", "shape")]
    for label, mask in [
        ("all", r >= 0),
        ("busy", ~quiet),
        ("quiet", quiet),
        ("steps", step & quiet),
        ("still", ~step & quiet),
    ]:
        compare(rows, "strict", "review", label, "late", frame, loss, pairs, mask)
        for k in ["team", "blank"]:
            p = pred[k]
            for threshold in [0.25, 0.35, 0.45, 0.55]:
                picks = np.flatnonzero(mask & (p >= threshold))
                if not len(picks):
                    continue
                ix = picks[np.unique(groups[picks], return_index=True)[1]]
                good = ix[late[ix]]
                if len(good) < 5:
                    continue
                lo, hi = bounds(late[ix], frame.series.to_numpy()[ix])
                rows.append(
                    dict(
                        split="strict",
                        policy="first",
                        scope=label,
                        task="late",
                        model=k,
                        threshold=threshold,
                        n=len(ix),
                        hits=len(good),
                        false=len(ix) - len(good),
                        eligible=len(np.unique(groups[mask])),
                        rate=len(good) / len(ix),
                        low=lo,
                        high=hi,
                        mean=p[ix].mean(),
                        median=np.median(lag[good]) / 64,
                        early=(lag[ix] < 64).sum(),
                    )
                )
                if k == "team" and threshold == 0.45 and label == "quiet":
                    for ok in (True, False):
                        ids = ix[late[ix] == ok]
                        if not len(ids):
                            continue
                        j = ids[(p[ids] - pred["blank"][ids]).argmax()]
                        a = frame.iloc[j]
                        print(a.pair, a["map"], a["round"], a.seconds, r[j], step[j], p[j], pred["blank"][j], lag[j])


def main():
    d, h = development()[:2]
    z = read()
    rows = []
    quiet(rows, z, d, h)
    for s in SPLITS:
        score(rows, z, d, s)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "shoalwatch.csv", index=False, float_format="%.10f")
    print(t.query("scope=='quiet' and policy=='first' and model=='team'").iloc[:, -11:].to_string(index=False))


if __name__ == "__main__":
    main()
