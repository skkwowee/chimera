"""Mimetite. Change only the two player supervision channels.
Adamite full uses incoming gun damage by 16 and 64 ticks. Try both
directions, future reports, and separate fresh and continued volleys.
Development only. No future event enters a held prediction.
"""

import time

import numpy as np
from adamiteextra16 import FILE as REF
from adamiteextra16 import build, rotate
from adamitenet16 import ROOT, development, g, k, prepare, targets, tensor, torch, train
from johannsenitenet16 import forward

FILE = ROOT / "mimetitenet-task-local.npz"


def events(z):
    c = k.events()
    at = (100 * z["r"].astype(np.int64)[:, None] + np.arange(10)) * 10**7 + z["t"][:, None]
    quiet = np.searchsorted(c["shot"], at, side="right") == np.searchsorted(c["shot"], at - 32)
    return quiet, *[forward(c, at, key) for key in ("shot", "give", "take")]


def designs(z):
    quiet, shot, give, take = events(z)
    live = z["live"]

    def pack(a, b):
        return np.stack([a & live, b & live], 2)

    incoming = pack(take <= 16, take <= 64)
    np.testing.assert_array_equal(incoming, z["labels"][:, :, :2])
    arms = dict(
        base=incoming,
        fire=pack(shot <= 8, shot <= 32),
        burst=pack(quiet & (shot <= 16), ~quiet & (shot <= 16)),
        both=pack(give <= 16, take <= 16),
        long=pack(give <= 64, take <= 64),
        mixed=pack(shot <= 8, take <= 64),
        reply=pack(quiet & (give <= 32), ~quiet & (give <= 32)),
    )
    arms["wrong"] = arms["both"][np.arange(len(live))[:, None], rotate(live)] & live[:, :, None]
    return arms


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    x = build(inputs, z)("full")
    a, b, *_, dead = targets(z)
    save = {key: z[key] for key in ("r", "t", "u")}
    arms = designs(z)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name, aux in arms.items():
            if split != "strict" and name not in ("base", "both", "burst", "long"):
                continue
            y = tensor(np.concatenate([aux, dead[:, :, None]], 2).astype("f"))
            p = np.mean([train(x, y, tensor(a), tensor(b), tr, te, seed, "split") for seed in (761, 762)], 0)
            np.testing.assert_allclose(p.sum(1), 1, atol=2e-6)
            if name == "base":
                with np.load(REF) as f:
                    for key in ("r", "t", "u"):
                        np.testing.assert_array_equal(z[key], f[key])
                    np.testing.assert_allclose(p, f[split + "_full"], atol=2e-6)
            save[split + "_" + name] = p
            print(split, name, round(time.monotonic() - start, 2), p[:, 0].mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
