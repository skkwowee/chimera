"""Which displacement interval predicts new support? Development only."""

from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene
from worldbroad16 import OUT, compare, fit
from worldfill16 import main as run
from worldinertia16 import OFF


def main():
    rows = []
    calls = []

    def moment(d, r, t, old, mid, now, h, s, v, aim, turn, target, stamp, onset, base, current):
        n = len(r)
        assert OFF[-3] == -8
        # Every ray starts at the read pose, changing only the extrapolated step.
        pos = now[:, :, :3]
        first = 2 * (mid[:, :, :3] - old[:, :, :3])
        last = 2 * (pos - mid[:, :, :3])
        prior = 2 * (old[:, :, :3] - t["x"][:, -3, :, :3])
        peer = rotate(old[:, :, 5] > 0)
        delta = last - first
        wrong = first + delta[np.arange(n)[:, None], peer]
        steps = {"prior": prior, "first": first, "last": last, "peer": wrong, "current": pos - old[:, :, :3]}
        eye = pos.copy()
        eye[:, :, 2] += 64 - 18 * now[:, :, 11]
        body = pos.copy()
        body[:, :, 2] += 45 - 14 * now[:, :, 11]
        source = {}
        for name, z in steps.items():
            step = z[h, s]
            source[name] = eye[h, s] + step / np.maximum(1, np.linalg.norm(step, axis=1, keepdims=True) / 70)
        rays = {key: np.zeros(len(h), bool) for key in steps}
        for name, ids in d.iloc[r[h]].reset_index(drop=True).groupby("map").indices.items():
            tri = np.fromfile(Path.home() / f".awpy/tris/de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
            scene = rtcore_scene.EmbreeScene()
            mesh = TriangleMesh(scene, tri)
            for k, x in source.items():
                a = h[ids]
                b = v[ids]
                rays[k][ids] = clear(scene, x[ids], eye[a, b]) | clear(scene, x[ids], body[a, b])
            del mesh, scene, tri
        np.testing.assert_array_equal(rays["current"], current[:, -3])

        def features(k):
            visible = rays[k]
            return np.c_[visible, visible * aim, visible * turn]

        designs = {k: np.c_[base, features(k)] for k in steps}
        designs["static"] = base
        designs["history"] = np.c_[base, features("prior"), features("first"), features("last")]
        designs["swapped"] = np.c_[base, features("prior"), features("first"), features("peer")]
        # Continuous movement can change while the projected ray stays blocked.
        toward = pos[h, v, :2] - pos[h, s, :2]
        toward /= np.maximum(1, np.linalg.norm(toward, axis=1, keepdims=True))

        def velocity(step):
            z = step[h, s, :2] / 70
            along = (z * toward).sum(1)
            across = np.abs(z[:, 0] * toward[:, 1] - z[:, 1] * toward[:, 0])
            return np.c_[along, across, np.linalg.norm(z, axis=1)]

        momentum = np.c_[designs["current"], velocity(prior), velocity(first)]
        designs["momentum"] = momentum
        designs["change"] = np.c_[momentum, velocity(delta)]
        designs["other"] = np.c_[momentum, velocity(delta[np.arange(n)[:, None], peer])]
        designs["speed"] = np.c_[designs["current"], velocity(pos - old[:, :, :3])]

        def count(z):
            return np.bincount(h, z, minlength=n)

        labels = np.c_[target, stamp <= 48, stamp <= 80, stamp <= 128]

        def score(split, meta, g, use, w, fold, *args):
            scores = {}
            keep = use & (count(np.ones(len(h))) > 0)
            assert not t["miss"][keep, -3].any()
            for name, x in designs.items():
                preds = []
                for label in labels.T:
                    coef = fit(x, label, np.arange(len(h)), w[:, h], True, pen=32)
                    preds.append(expit((x * coef[fold[h]]).sum(1)))
                preds = np.stack(preds, 1)
                scores[name] = np.column_stack([count(z) for z in ((preds - labels) ** 2).T])
                for group, subset in [("all", np.ones(len(h), bool)), ("early", (onset > 0) & (onset <= 8))]:
                    ok = use[h] & subset
                    for idx in [0, 3]:
                        risk = np.where(ok, preds[:, idx], -1)
                        peak = np.zeros(n)
                        np.maximum.at(peak, h, risk)
                        pick = np.full(n, len(h))
                        np.minimum.at(pick, h, np.where(peak[h] == risk, np.arange(len(h)), len(h)))
                        flag = peak >= 0.1
                        called = pick[flag]
                        good = called[labels[called, idx]]
                        lead = (stamp[good] - 16) / 64 if idx else np.full(len(good), 0.25)
                        calls.append(
                            dict(
                                split=split,
                                model=name,
                                subset=group,
                                endpoint="late" if idx else "coverage",
                                pairs=ok.sum(),
                                events=(ok & labels[:, idx]).sum(),
                                reads=(count(ok) > 0).sum(),
                                event_reads=(count(ok & labels[:, idx]) > 0).sum(),
                                calls=len(called),
                                hits=len(good),
                                errors=len(called) - len(good),
                                expected=peak[flag].sum(),
                                median_s=np.median(lead) if len(lead) else np.nan,
                                half_s=(lead >= 0.5).sum(),
                                changed=(ok & (rays["last"] != rays["first"])).sum(),
                                new_open=(ok & ~rays["first"] & rays["last"] & labels[:, idx]).sum(),
                            )
                        )
            tests = (
                [("last", k) for k in ["static", "prior", "first", "peer", "current"]]
                + [("history", k) for k in ["swapped", "current", "last"]]
                + [
                    ("current", "prior"),
                    ("change", "momentum"),
                    ("change", "other"),
                    ("change", "current"),
                    ("speed", "current"),
                ]
            )
            compare(rows, meta, g, keep, 16, "motion", split, scores, tests, ["coverage", "to48", "to80", "to128"])
            print(split, keep.sum(), flush=True)

        return score

    run(moment)
    pd.DataFrame(rows).to_csv(OUT / "worldmoment16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldmoment16_calls.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
