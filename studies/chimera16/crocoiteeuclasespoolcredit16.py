"""Exact three-group Shapley decomposition of model loss when refreshing gaze after a death."""

import numpy as np
from crocoiteeuclasespooldata16 import data, folds, read, store
from crocoiteeuclasespoolfield16 import axis, bearings, project
from crocoiteeuclasespooltrain16 import expit


def rebuild(o, ray, base, mask):
    live = o["live"]
    target = live[:, :, None] & live[:, None, :] & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)
    pose = o["x"].astype(float)
    old = project(axis(pose[:, 2])[:, :, None], bearings(pose[:, -1])).astype(ray["angle"].dtype)
    old[o["lag"] == 0] = ray["angle"][o["lag"] == 0]
    angle = np.where(mask, ray["angle"], old)
    clear = target & ray["wall"] & ~ray["smoke"]
    focus = np.exp(-angle / 15) * target * (1 - ray["flash"] / 2).clip(0, 1)[:, :, None]
    z = np.stack([focus, focus * clear, clear, focus * focus.transpose(0, 2, 1)], 3)
    return np.c_[base, z[:, :5].max((1, 2)), z[:, 5:].max((1, 2))]


def main():
    b, *_ = data()
    o = read("data", store)
    f = read("field", store)
    ray = read("ray", store)
    w = read("train", store)
    ref = read("apply", store)
    actor = np.arange(10)
    killer = actor == o["u"][:, None]
    ally = actor // 5 == o["v"][:, None] // 5
    roles = np.where(killer, 1, np.where(ally, 2, 4))
    out = {}

    def run(tag, mask):
        x = rebuild(o, ray, f["base"], mask)
        for k, _, te in folds(b, o["src"]):
            z = w[k + "nowwin"][te]
            p = expit(z[:, 0] + (z[:, 1:] * x).sum(1))
            out[k + tag] = p
            if tag in ["0", "7"]:
                np.testing.assert_allclose(p, ref[k + ("now" if tag == "7" else "old") + "direct"], atol=1e-6)

    for group in range(8):
        run(str(group), ((roles & group) > 0)[:, :, None])
    incoming = ally[:, :, None] & killer[:, None, :]
    clear = ray["wall"] & ~ray["smoke"] & (ray["flash"] < 0.01)[:, :, None]
    for tag, mask in [
        ("incoming", incoming),
        ("clear", clear),
        ("visible", incoming & clear),
        ("obscured", incoming & ~clear),
    ]:
        run(tag, mask)
        run("except" + tag, ~mask)
    np.savez(store("credit"), **out)


if __name__ == "__main__":
    main()
