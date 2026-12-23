"""Re-anchor to a subsequent observed kill under an unchanged absolute deadline."""

import numpy as np
from crocoiteeuclasenovadata16 import rotate
from crocoiteeuclasenovalaw16 import path as previous
from crocoiteeuclaseopalinerace16 import order
from crocoiteeuclasepearlscore16 import SPLITS, load, old, path, truth


def select(b, z):
    label, times, valid = truth(b)
    victim, gun = order(b)[:2]
    s = b["s"]
    r = z["r"][s]
    tick = z["t"][s]

    def code(r, t, j):
        return (r.astype(np.int64) * 10**7 + t) * 10 + j

    lookup = code(r, tick, b["killer"])
    keys, idx = np.unique(lookup, return_index=True)
    first = np.flatnonzero(valid & (times[:, 0] < 128))
    target = code(r[first], tick[first] + times[first, 0], gun[first, 0])
    ok = np.isin(target, keys)
    row = np.flatnonzero(ok)
    newer = idx[np.searchsorted(keys, target[ok])]
    _, keep = np.unique(newer, return_index=True)
    row = row[keep]
    newer = newer[keep]
    orig = first[row]
    assert (r[orig] == r[newer]).all()
    assert not b["alive"][newer, victim[orig, 0]].any()
    assert np.array_equal(gun[orig, 0], b["killer"][newer])
    residual = 128 - times[orig, 0]
    lag = times[orig, 1] - times[orig, 0]
    y = np.isin(label[orig], [3, 7])
    # Validate a common goal against fresh victim labels.
    v = order(b)[0][newer, 0]
    observed = (v == b["killer"][newer]) & (times[newer, 0] <= residual)
    np.testing.assert_array_equal(y, observed)
    print(len(first), len(orig), len(np.unique(r[orig])), y.sum(), np.median(residual))
    return dict(row=row, newer=newer, orig=orig, lag=lag, time=residual, y=y)


def next_death(rate, remaining):
    survive = np.ones(len(rate))
    pred = np.zeros((len(rate), 10))
    for h in range(4):
        v = rate[..., h].astype(float).sum(2)
        total = v.sum(1)
        amt = np.clip(remaining - 32 * h, 0, 32) / 32
        moved = -np.expm1(-total * amt)
        pred += v * (survive * moved / total.clip(1e-16))[:, None]
        survive *= 1 - moved
    np.testing.assert_allclose(pred.sum(1) + survive, 1, atol=1e-8)
    return pred


def main():
    b, z, _, _ = load()
    a = select(b, z)
    newer = a["newer"]
    slot = b["killer"][newer]
    other = rotate(b["alive"])[newer, slot]
    ix = np.arange(len(slot))
    a.update(slot=slot, swap=other != slot)
    with np.load(path("law")) as f, np.load(old("gradient")) as g, np.load(previous("base")) as ref:
        for split in SPLITS:
            k = split + "_"
            np.testing.assert_array_equal(b[k + "te"][:, newer], b[k + "te"][:, a["orig"]])
            rate = g[split][newer]
            fresh = next_death(rate * 1.025, a["time"])
            x = fresh[ix, slot]
            prior = f[k + "project_diag"][a["row"], 1]
            for key, v in dict(
                fresh=x,
                wrong=fresh[ix, other],
                prior=prior,
                plain=next_death(ref[split][newer], a["time"])[ix, slot],
                blind=f[k + "move_diag"][a["row"], 1],
                cue=f[k + "cue_diag"][a["row"], 1],
                half=0.5 * (x + prior),
                small=0.9 * x + 0.1 * prior,
                raised=next_death(rate * 1.1, a["time"])[ix, slot],
            ).items():
                a[k + key] = v
    np.savez(path("refresh"), **a)


if __name__ == "__main__":
    main()
