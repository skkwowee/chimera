"""Hold training rounds fixed and compare directional attack, help, and response proxies."""

import numpy as np
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclasewarpgrow16 import data, folds, read, setup, store
from crocoiteeuclasewarpsample16 import expit, fit, relay


def pressure(live, x, ray, cues):
    idx = np.arange(len(live))[:, None]
    alt = rotate(live)
    pos = x[:, -1, :, 2:5]
    legal = live[:, :, None] & live[:, None, :] & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)
    line = ray["wall0"] & ~ray["smoke0"] & legal
    focus = np.exp(-ray["angle0"] / 15) * (1 - ray["flash0"][:, :, None] / 2).clip(0, 1)
    hit = line * focus
    near = np.exp(-np.linalg.norm(pos[:, None] - pos[:, :, None], axis=3) / 800)

    def net(v):
        t = v.reshape(-1, 2, 5).max(2)
        return t[:, 0] - t[:, 1]

    def edge(risk):
        reply = risk.transpose(0, 2, 1)
        other = (risk.sum(2, keepdims=True) - risk).clip(0, 1)
        return np.c_[net((risk * (1 - reply)).max(2)), net((risk * other).max(2)), net((risk * reply).max(2))]

    yield "edge", edge(hit)
    yield "swap", edge(line * focus[idx, alt])
    yield "lag", edge(line * np.exp(-ray["angle32"] / 15) * (1 - ray["flash32"][:, :, None] / 2).clip(0, 1))
    for tag, v in [("cue", np.broadcast_to(np.arange(10), live.shape)), ("fakecue", alt)]:
        fire, step = cues.any(1)[idx, v].transpose(2, 0, 1)
        yield tag, np.c_[net((hit * fire[:, :, None]).max(2)), net((focus * near * legal * step[:, None, :]).max(2))]


def main():
    b, d, src, n, f, a, count, route = data()
    at, source, r, y, train, test = setup(b, d, src, n, f, a)
    ex = read("expand", store)
    orig = dict(pressure(f["live"], n["x"], read("ray", relay), n["cue"]))
    extra = dict(pressure(ex["live"], ex["x"], read("ray", store), ex["cue"]))
    opts = {tag: train[tag] for tag in ["pressure", "rich", "fake"]}
    for tag in orig:
        opts[tag] = np.c_[train["pressure"], np.vstack([orig[tag], extra[tag]])]
    out = {}
    for k, tr, te in folds(b, source):
        weight = tr / np.bincount(r)[r]
        weight *= 500 / weight.sum(1, keepdims=True)
        for tag, x in opts.items():
            for pen in [0.1, 0.5, 1] if tag in ["rich", "pressure", "fake"] else [3]:
                w = fit(x, y, weight, pen)[te[: len(src)]]
                out[k + tag + str(int(pen * 10))] = expit(w[:, 0] + (x[: len(src)] * w[:, 1:]).sum(1))
            print(k, tag)
    np.savez(store("constrain"), **out)


if __name__ == "__main__":
    main()
