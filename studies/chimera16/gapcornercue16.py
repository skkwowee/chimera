"""Which through-death cues contribute beyond aim and projected motion?

Compare separately refitted competing-pair models. Rotate emitters of
weapon_fire among living allies. Reassign footstep receivers within side.
Compare equal 0.25s shot counts shifted by half a second. Steps are range indicators
with incomplete demo coverage, not player audio. Development only.
"""

import numpy as np
import pandas as pd
from gapcornerfit16 import aggregate, fields, train
from gapdouble16 import setup
from gapfresh16 import rotate
from gapreplytiming16 import timeline
from history16 import OUT, development, load_forecasts


def build(r, e, a, b, forms):
    with np.load(OUT / "gaplivecache-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        x, fire = z["x"][:, -1], z["fire"]
    with np.load(OUT / "gapliveview-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        steps = z["step"].any(1)
    with np.load(OUT / "gapcorner-local.npz") as z:
        reverse = z["rev"]
    peer = rotate(x[..., 5] > 0)
    base = forms["corners"]
    q = forms["cues"][:, base.shape[1] :]
    assert q.shape[1] == 14
    vis = q[:, [0, 1, 2, 6, 7, 8, 9, 13]]
    step = q[:, [3, 10]]
    shot = q[:, [4, 5, 11, 12]]

    def firing(i):
        return np.c_[fire[e, -2:, i].sum(1), fire[e, :, i].sum(1)]

    np.testing.assert_array_equal(firing(a), shot[:, :2])
    np.testing.assert_array_equal(steps[e, b, a], step[:, 0])
    other = firing(peer[e, a])
    recv = steps[e, b, peer[e, a]]
    earlier = fire[e, 2:4, a].sum(1)
    return dict(
        visual=np.c_[base, vis],
        sound=np.c_[base, shot, step],
        no_step=np.c_[base, vis, shot],
        no_fire=np.c_[base, vis, step],
        wrong_listener=np.c_[base, vis, shot, recv, recv[reverse]],
        wrong_shooter=np.c_[base, vis, step, other, other[reverse]],
        last_quarter=np.c_[base, vis, step, shot[:, [0, 2]]],
        past_quarter=np.c_[base, vis, step, earlier, earlier[reverse]],
    )


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    t = timeline(h)
    r, e, a, b, role, target, forms = fields(d, h, t)
    models = build(r, e, a, b, forms)
    rows = []
    for split in ("maps", "teams", "extra"):
        use, pred = train(d, n, r, e, target, models, split)
        idx = r[use]
        sel = use[e]
        pos = use.cumsum()[e[sel]] - 1
        with np.load(OUT / f"gapcornerfit-{split}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], idx)
            np.testing.assert_array_equal(z["e"], pos)
            np.testing.assert_array_equal(z["a"], a[sel])
            pred.update(corners=z["corners"], cues=z["cues"])
        with np.load(OUT / f"gapfreshvalue-{split}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], idx)
            val = z["role_values"]
        np.savez_compressed(OUT / f"gapcornercue-{split}-local.npz", r=idx, e=pos, a=a[sel], b=b[sel], **pred)
        truth = np.eye(5)[t["reply"][idx]]
        actual = np.eye(11)[t["second_killer"][idx] + 1]
        y = d.win.to_numpy()[idx]
        loss = {}
        for k, v in pred.items():
            q = aggregate(idx, pos, role[sel], v, 4)
            actor = aggregate(idx, pos, a[sel], v, 10)
            loss[k] = dict(
                role=((q - truth) ** 2).sum(1),
                shooter=((actor - actual) ** 2).sum(1),
                any=(q[:, 0] - truth[:, 0]) ** 2,
                round=((q * val).sum(1) - y) ** 2,
            )
        diff = setup(d, idx)
        for k, j in [
            ("cues", "corners"),
            ("visual", "corners"),
            ("sound", "corners"),
            ("cues", "sound"),
            ("cues", "no_step"),
            ("cues", "no_fire"),
            ("cues", "wrong_listener"),
            ("cues", "wrong_shooter"),
            ("last_quarter", "past_quarter"),
            ("cues", "last_quarter"),
            ("last_quarter", "no_fire"),
        ]:
            for metric, v in loss[k].items():
                rows.append(
                    dict(
                        split=split,
                        metric=metric,
                        model=k,
                        ref=j,
                        n=len(idx),
                        brier=v.mean(),
                        **diff(loss[j][metric] - v),
                    )
                )
        print(split, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapcornercue.csv", index=False)
    print(out.query("split=='maps' and metric=='role'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
