"""Relearn individual gun death risk for every living player on the full 192-tick panel."""

import numpy as np
from crocoiteeuclasejoltwin16 import V, load_data
from crocoiteeuclaselumencap16 import SPLITS, drift, fit, load, store
from crocoiteeuclaselumenfield16 import ledger, markers, raw, rotate
from scipy.special import expit


def fields(s, lm, act, wrong=False):
    n = len(lm)
    r = np.arange(n)[:, None]
    xyz = s["xyz"]
    axis = s["axis"]
    if wrong:
        axis = axis[r, rotate(lm)]
    delta = xyz[:, None] - xyz[:, :, None]
    dist = np.linalg.norm(delta, axis=3).clip(1)
    aim = np.exp(-7 * np.arccos(((axis[:, :, None] * delta).sum(3) / dist).clip(-1, 1)))
    cross = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    mask = cross & lm[:, None] & lm[:, :, None]
    decay = mask * np.exp(-s["age"][:, None, None] / 96)
    visible = s["view"]
    near = np.exp(-dist / 850)
    clear = 1 - (s["remain"] / 2).clip(0, 1)
    lock = aim * visible * clear[:, :, None]
    ready = (s["x"][:, :, 8] > 0) & (s["x"][:, :, 9] == 0)
    fire = act[:, :, 5]
    threat = lock * ready[:, :, None] * decay
    # j's teammates aiming back at i, excluding j itself.
    support = np.maximum(0, threat.sum(1)[:, None, :] - threat).transpose(0, 2, 1)

    def both(*items):
        cols = []
        for v in items:
            q = decay * v
            cols.extend([q.max(1), q.max(2)])
        return np.stack(cols, 2)

    return dict(
        dist=both(near, near * visible),
        aim=both(aim, lock),
        ready=both(lock * ready[:, :, None], aim * s["veil"], lock * fire[:, :, None]),
        ally=both(lock * support, support * aim, lock * fire[:, None, :]),
    )


def inputs():
    b, z, _, _ = load()
    with np.load(drift("clock")) as f:
        c = dict(f)
    row, slot, x, opt = markers(b, z, c, 192, ledger(b, z))
    with np.load(store("snap")) as a:
        q = a["q"]
        now = raw(a, "all", 0)
        old = raw(a, "all", 16)
    i = np.searchsorted(q, row)
    np.testing.assert_array_equal(q[i], row)
    lm = np.zeros((len(q), 10), bool)
    lm[i, slot] = True
    act = np.zeros((len(q), 10, 8))
    act[i, slot] = opt["all"][:, ::3]
    age = now["age"][i]
    base = np.c_[x, opt["all"], age / 192, age <= 8, age <= 32, now["shot"][i]]
    designs = {"act": base}
    for tag, s, wrong in (("now", now, False), ("wrong", now, True), ("lag", old, False)):
        f = fields(s, lm, act, wrong)
        a = np.c_[base, f["dist"][i, slot]]
        g = np.c_[a, f["aim"][i, slot]]
        if tag == "now":
            designs["range"] = a
            designs["aim"] = g
            designs["ready"] = np.c_[g, f["ready"][i, slot]]
        designs[tag] = np.c_[g, f["ready"][i, slot], f["ally"][i, slot]]
    label = (c["lag"][row, slot] > 192) & (c["lag"][row, slot] <= 384)
    return b, row, slot, designs, label


def main():
    b, row, slot, designs, y = inputs()
    f, _ = load_data()
    keep = f["keep"][row]
    capped = ((f["y"] | f["follow"]) @ np.eye(10)[V])[row, slot]
    print(len(row), y.sum(), capped[keep].sum())
    out = dict(row=row, slot=slot, label=y, cap=capped)
    for tag, x in designs.items():
        for split in SPLITS:
            tr = b[split + "_tr"][:, row] & keep
            te = b[split + "_te"][:, row].argmax(0)
            for key, target in (("full", y), ("cap", capped)):
                if key == "cap" and tag not in ("now", "act", "range"):
                    continue
                w = fit(x, target, tr, 250)[te]
                out[split + "_" + tag + "_" + key] = expit(w[:, 0] + (w[:, 1:] * x).sum(1))
        print(tag)
    np.savez(store("risk"), **out)


if __name__ == "__main__":
    main()
