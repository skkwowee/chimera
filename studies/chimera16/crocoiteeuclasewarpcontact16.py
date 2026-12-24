"""Forecast next casualties at kills from ordinary reads in the same training demos."""

import numpy as np
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclaserelaypair16 import axis, project
from crocoiteeuclaserelayroster16 import labels
from crocoiteeuclasewarpsample16 import data, expit, fit, folds, keel, loom, read, relay, store


def options(x, q, live, cues, path):
    row, v = np.where(live)
    other = rotate(live)
    x = x.astype(float)
    hp = x[:, -1, :, 0] / 100
    reach = np.exp(-path[:, -1] / 900)
    pos = x[:, -1, :, 2:5]
    gap = pos[:, None] - pos[:, :, None]
    dist = np.linalg.norm(gap, axis=-1)
    legal = live[:, :, None] & live[:, None, :] & (np.arange(10)[None, :, None] // 5 != np.arange(10) // 5)
    near = legal * np.exp(-dist / 700)
    speed = np.linalg.norm(pos - x[:, -2, :, 2:5], axis=2) / 32
    count = live.reshape(-1, 2, 5).sum(2)
    base = np.c_[v // 5, count[row], hp[row, v], reach[row, v], speed[row, v], near.max(2)[row, v], near.sum(2)[row, v]]
    yield "base", base
    idx = np.arange(len(x))[:, None]
    sight = legal & q["wall0"] & ~q["smoke0"]
    gap[:, :, :, 2] += -19 - 14 * x[:, -1, None, :, 7] + 18 * x[:, -1, :, None, 7]
    bearing = gap / np.linalg.norm(gap, axis=3, keepdims=True).clip(1)
    old = project(axis(x[:, 0])[:, :, None], bearing)

    def field(angle, flash):
        focus = np.exp(-angle / 15) * (1 - flash[:, :, None] / 2).clip(0, 1)
        risk = sight * focus
        support = risk.sum(1)[:, None, :] - risk
        block = np.stack(
            [
                sight.any(1),
                sight.any(2),
                risk.max(1),
                risk.max(2),
                risk.sum(1),
                (risk * support).max(2),
                (risk * near).max(1),
                (focus * near).max(1),
                flash,
            ],
            2,
        )
        return np.c_[base, block[row, v]]

    view = field(q["angle0"], q["flash0"])
    yield "view", view
    yield "wrong", field(q["angle0"][idx, other], q["flash0"][idx, other])
    yield "stale", field(old, q["flash0"])
    for tag, w in [("cue", v), ("fake", other[row, v])]:
        yield tag, np.c_[view, cues[row, :9, w].any(1), cues[row, 9:, w].any(1)]


def main():
    b, d, src, n, f, a, count, route = data()
    at = read("access", keel)
    z = read("anchor", loom)
    ex = read("expand", store)
    ray = read("ray", store)
    orig = read("ray", relay)
    # Thin sampled training times by fixed grid index within round, independent of outcomes.
    take = (np.r_[n["age"], ex["age"]] - 32) % 256 == 0

    def flat(x, y):
        return np.concatenate([x, y])[take]

    live = flat(f["live"], ex["live"])
    q = {k: flat(orig[k], ray[k]) for k in ["angle0", "wall0", "smoke0", "flash0"]}
    x = flat(n["x"][:, [1, 2, 3]], ex["x"][:, [1, 2, 3]])
    path = flat(a["route"], ex["path"])
    cues = flat(n["cue"], ex["cue"])
    delay = flat(f["delay"], labels(ex))
    row, v = np.where(live)
    target = (delay[row, v] <= 128) & (delay[row, v] == delay.min(1)[row])
    test = dict(options(z["x"][:, [0, 1, 4]], z, at["live"], z["cues"][:, ::-1, :, :2], at["path"]))
    out = {}
    print(len(row), target.sum())
    for name, features in options(x, q, live, cues, path):
        for k, tr, te in folds(b, np.r_[src, ray["ref"]]):
            fold = te[at["i"]][np.where(at["live"])[0]]
            for tag, mask in [("extra", row >= 0), ("old", row < take[: len(src)].sum())]:
                if tag == "old" and name != "view":
                    continue
                w = fit(features[mask], target[mask], tr[:, take][:, row[mask]], 125)[fold]
                out[k + tag + name] = expit(w[:, 0] + (test[name] * w[:, 1:]).sum(1))
        print(name)
    np.savez(store("contact"), **out)


if __name__ == "__main__":
    main()
