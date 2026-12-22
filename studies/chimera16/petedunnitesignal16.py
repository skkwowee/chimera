"""Petedunnite. Predict the first quarter second after a hypothetical kill.

Use Esseneite Risk and all the same folds and training draws. The
three state bits mark gun injury from somebody besides the victim
through the kill, a subsequent opposing gun injury survived through
its tick in the next 16 ticks, and another gun kill by the new
finisher in those 16 ticks. Round end stops the clock. Do not
count fatal wounds as a precursor. Death timing and all actions
are labels only. Wound links only the pre-kill bit. Direct keeps
the heads separate. Chain links all three. Development only.
"""

import time

import numpy as np
from arfvedsonitechain16 import OUT, local, window
from esseneiterisk16 import OPP, ROOT, SEEDS, cases, features, fit, inputs, outcome, setup, tensor, torch

FILE = ROOT / "petedunnitesignal-response-local.npz"
MAIN = ("chain", "direct", "wound")
TEST = ("wrong", "borrow", "mute")


def states(z):
    death, code, who, lag, end = outcome(z)
    u, i, j = np.where(death)
    at = z["tick"][u] + lag[u, i, j]
    shooter = local(z)[u, OPP[i, j]]
    with np.load(OUT / "popfire-local.npz") as f:
        a, e = window(f["events"], z["r"][u], at, 16)
    _, t, o, v, g, k, h = e.T
    ok = (o >= 0) & (v >= 0) & (o // 5 != v // 5) & (g == 1)
    before = t < z["tick"][u[a]] + end[u[a], i[a], j[a]]
    hit = ok & (k == 0) & (h > 0) & (v == shooter[a]) & before
    kill = ok & (k == 1) & (o == shooter[a])
    state = (code >= 4).astype(int)
    for flag, bit in ((hit, 2), (kill, 4)):
        b = np.unique(a[flag])
        state[u[b], i[b], j[b]] += bit
    return np.ones(len(z["r"]), bool), death, state, who, lag, end


def run():
    start = time.monotonic()
    z, b, kit, _, mask, splits, m, save = setup()
    use, death, code, who, _, _ = states(z)
    mask = mask & use[:, None, None]
    death = death & use[:, None, None]
    u, i, j, ix = cases(mask, m, death)
    h = m[u]
    y = tensor((code[u, i, j] * 13 + who[u, i, j])[:, None])
    print("train pool, possible, actual", ix.sum(), h.sum(), (h & ix).sum(), flush=True)
    save.update(row=np.where(mask[m])[0], victim=i[h], foe=j[h])
    for key in MAIN + TEST:
        x, role = features(inputs(z, b, kit, key if key in TEST and key != "wound" else "flat"), u, i, j, mask)
        for s, (train, test) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            tr = train[:, u] & ix[None]
            te = test[:, u] & h[None]
            np.testing.assert_array_equal(te.sum(0), h)
            assert not (train & test).any()
            v = (
                torch.stack([fit(x, role, y, tr, te, seed, "clock" if key == "wound" else key) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            np.testing.assert_allclose(v[:, :13].sum(1), 1, atol=2e-6)
            np.testing.assert_allclose(v[:, 13:].sum(1), 1, atol=2e-6)
            assert v[np.arange(len(v)), 1 + i[h] % 5].max() < 1e-6
            save[s + "_" + key] = v
            loss = ((1 - v[ix[h], 0] - (who[m][death[m]] > 0).astype(float)) ** 2).mean()
            print(s, key, round(time.monotonic() - start, 2), loss, flush=True)
        del x
    ROOT.mkdir(exist_ok=True, parents=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    run()
