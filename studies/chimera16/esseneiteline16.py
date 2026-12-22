"""Esseneite. Will a teammate get a line on the next killer?

Jadeite future probes at 125, 250, 375 ms as supervision only.
Restrict training and scoring to clocks with these samples scheduled,
retaining early deaths and round endings. Among the victim's other
living teammates identify a new line to this particular finisher,
a line seen both now and later, and any gun damage to that finisher
by such teammates through the new kill. The two lines may be held
by different teammates. No readiness gate in a line. Later samples
can follow the reply. This study tests joint prediction only.
The possible finisher is an input role at every held decision.
The actual finisher, future damage and timing are labels only.
Use the same encoder and fitting schedule as Esseneite Risk.
Direct separates outcomes, Chain uses all three indicators and
Wound uses only injury. Development spectator information only.
"""

import time

import numpy as np
from esseneiterisk16 import OPP, ROOT, SEEDS, cases, features, fit, inputs, outcome, setup, tensor, torch
from jadeiterays16 import FILE as RAYS

FILE = ROOT / "esseneiteline-reply-local.npz"
MAIN = ("chain", "direct")
TEST = ("wound", "wrong", "borrow", "mute")


def states(z):
    death, code, who, lag, end = outcome(z)
    with np.load(RAYS) as f:
        for key in ("r", "tick", "dt", "killer"):
            np.testing.assert_array_equal(z[key], f[key])
        use = f["use"]
        y = f["y"]
    present = y[..., 0][:, OPP]
    later = y[..., 1:].any(-1)[:, OPP]
    other = np.arange(10)[:, None, None] % 5 != np.arange(5)
    fresh = (later & ~present & other).any(3)
    again = (later & present & other).any(3)
    # Risk's Clock arm links just the low bit, here ally injury.
    state = (code >= 4).astype(int) + 2 * fresh + 4 * again
    return use, death, state, who, lag, end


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
