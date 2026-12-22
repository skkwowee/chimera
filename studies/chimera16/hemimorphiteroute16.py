"""Hemimorphite. Combine all-rival alignment, survival and site access.

Exploratory spectator-only refits. Integrate each proposed 16-state
distribution at the same projected resources and plant prices. Test
angle to every living opponent, including hidden ones, with current
and lagged bearings. Keep the existing pair estimates for these
controls. Combined uses the new smoothed direct blend and both
line-limited and unrestricted channels. Training labels only in fits.
"""

import numpy as np
import pandas as pd
from hemimorphiteangle16 import FILE as ANGLE
from hemimorphitebank16 import OUT, read
from hemimorphitescore16 import balance, compare, laws, load, norm, targets
from hemimorphitevalue16 import branches, force, forecasts, grid, pressure
from rhodonitecue16 import groups
from rhodonitecue16 import load as injuries
from tidetail16 import intervals

FILE = OUT / "hemimorphiteroute-review-local.npz"


def prepare(z, h):
    d, t = injuries()
    idx = z["idx"][h]
    o = {k: v[idx] for k, v in t.items()}
    for k in ("r", "tick", "i", "j", "win"):
        np.testing.assert_array_equal(o[k], z[k][h])
    frame = d.iloc[o["r"]].reset_index(drop=True)
    frame["seconds"] = (o["tick"] + 16 - o["start"]) / 64
    o["frame"] = frame
    o["cur"] = o["x"][:, 4]
    o["live"] = o["cur"][:, :, 5] > 0
    o["team"] = np.stack([o["own"], ~o["own"]], 1)
    slot = np.arange(10)
    o["other"] = o["live"] & ~((o["j"][:, None] == slot) | (o["i"][:, None] == slot))
    o["size"] = z["size"][h]
    o["lost"] = z["lost"][h]
    truth, remain, basic, valid = branches(o)
    material, f = force(o, remain)
    dist = grid(o)
    access = pressure(o, remain, f, dist, "forward")
    extra = dict(forward=np.concatenate([material, access], 2), material=material, compact=material[:, :, :0])
    return d, o, basic, extra, truth, valid, dist


def main():
    z = read()
    h = z["age"] == 16
    d, o, basic, extra, truth, valid, dist = prepare(z, h)
    frame = d.iloc[z["r"]]
    y, joint = targets(z)
    plant = o["plant"] - o["tick"] - 16 <= 20 * 64
    rows = []
    for s, cv in groups(d, o):
        g = load(z, ANGLE, s)
        pa, p, w, base = laws(z, s)
        v = {k: pa["previous"][:, :, None] * norm(q) for k, q in g.items()}
        v.update(visible=p["linked"], prior=p["prior"], previous=p["previous"], mix=p["mix"])
        v["combined"] = pa["blend"][:, :, None] * norm(g["union"])
        rules = dict(
            angle=("visible", "dry", "past", "wrong", "rewind", "free", "static_only"),
            union=("angle", "prior", "both", "visible"),
            combined=("previous", "union", "mix"),
        )
        compare(rows, z, frame, s, "joint", v, joint, rules)
        compare(rows, z, frame, s, "balance", {k: balance(q) for k, q in v.items()}, balance(joint), rules)
        compare(rows, z, frame, s, "outside", {k: q.sum(1) for k, q in v.items()}, joint.sum(1), rules)

        def flatten(q):
            return q[h].transpose(0, 2, 1).reshape(-1, 16)

        new = flatten(v["combined"])
        assert not new[~valid].any()
        labels = dict(win=o["win"], plant=plant ^ (o["j"] >= 5))
        out = forecasts(o, z["budget"][h], truth, basic, extra, new, cv, labels, flatten(v["previous"]))
        out["win"]["assets"] = w["assets"][h]
        for task, a in out.items():
            target = plant if task == "plant" else o["win"]
            for scope, ix in [("all", np.arange(len(truth))), ("first", np.unique(o["r"], return_index=True)[1])]:
                ref = (target[ix] - a["forward"][ix]) ** 2
                for k, t in a.items():
                    if k == "forward":
                        continue
                    cost = (t[ix] - target[ix]) ** 2
                    report = intervals(o["frame"].iloc[ix], np.ones(len(ix)), (cost - ref)[:, None])
                    rows.append(
                        dict(
                            split=s,
                            age=16,
                            scope=scope,
                            task=task,
                            model="forward",
                            ref=k,
                            n=len(ix),
                            score=ref.mean(),
                            base=cost.mean(),
                            gain=(cost - ref).mean(),
                            **{m: val[0] for m, val in report.items()},
                        )
                    )
                print(s, task, scope, ref.mean(), flush=True)
        if s == "strict":
            np.testing.assert_allclose(((o["win"] - out["win"]["blend_forward"]) ** 2).mean(), 0.1474122839, atol=1e-8)
            np.savez_compressed(
                FILE,
                law=v["combined"][h],
                win=out["win"]["forward"],
                old=out["win"]["blend_compact"],
                plant=out["plant"]["forward"],
                actual=plant,
                r=o["r"],
                tick=o["tick"] + 16,
                dist=dist[:, 1],
                truth=truth,
                lead=o["plant"] - o["tick"] - 16,
            )
    pd.DataFrame(rows).to_csv(OUT / "hemimorphiteroute.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
