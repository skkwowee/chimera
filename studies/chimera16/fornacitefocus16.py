"""Fornacite. Which slot is the strongest rival facing?
Choose the alternative teammate with highest incoming threat, then
examine their recent emissions and directed exchanges with the same
opponent. Controls delay the histories or reassign the emitter.
No assumption of audibility or awareness.
"""

import time

import numpy as np
from adamitenet16 import k as scene
from carminitenet16 import ROOT, development, fit, g, prepare, rotate, tensor, torch, truth
from carminitescore16 import OLD, forecasts, risk
from mimetitefocus16 import m

FILE = ROOT / "fornacitefocus-target-local.npz"


def design(inputs, z):
    a = inputs["stride"].cpu().numpy().reshape(-1, 5, 5, 58)
    b = a.transpose(0, 2, 1, 3)
    other = np.concatenate(
        [
            b[:, :, :, 14:28],
            b[:, :, :, :14],
            b[:, :, :, 35:42],
            b[:, :, :, 28:35],
            b[:, :, :, 42:54],
            b[:, :, :, 56:58],
            b[:, :, :, 54:56],
        ],
        3,
    )
    v = np.concatenate([a, other], 1)
    threat = v[:, :, :, 41] * (1 - v[:, :, :, 19]) * (0.05 + v[:, :, :, 36] + v[:, :, :, 37]) + 0.1 * v[:, :, :, 38] * (
        v[:, :, :, 38] >= np.exp(-2)
    )
    peak = np.take_along_axis(v, threat.argmax(2)[:, :, None, None], 2)[:, :, 0] * (threat.max(2) > 0)[:, :, None]
    x = np.concatenate(
        [
            v.max(2)[:, :, :14],
            peak[:, :, 14:42],
            peak[:, :, 54:],
            v[:, :, :, 28:42].max(2),
            threat.sum(2, keepdims=True),
        ],
        2,
    )
    # The other four players on the same side share opponent order.
    slot = np.arange(10)
    row = np.arange(len(v))[:, None]
    j = threat.argmax(2)
    own = v.reshape(len(v), 2, 5, 5, 58)
    help_line = own[:, :, :, :, 34] * (1 - own[:, :, :, :, 5]) * (0.05 + own[:, :, :, :, 29] + own[:, :, :, :, 30])
    danger = threat.reshape(len(v), 2, 5, 5)
    best = threat.max(2)
    second = threat.copy()
    second[row, slot, j] = 0
    k = second.argmax(2)
    q = v[row, slot, k]
    rival = q[:, :, [14, 16, 19, 21, 22, 23, 27, 28, 34, 36, 37, 38, 41, 56, 57]] * (second.max(2) > 0)[:, :, None]

    def companions(choice):
        protect = help_line[row, slot // 5, :, choice].copy()
        exposed = danger[row, slot // 5, :, choice].copy()
        protect[row, slot, slot % 5] = 0
        exposed[row, slot, slot % 5] = 0
        return (
            np.stack(
                [
                    protect.max(2),
                    protect.sum(2),
                    exposed.max(2),
                    exposed.sum(2),
                    best * protect.max(2),
                    best * exposed.max(2),
                ],
                2,
            )
            * (best > 0)[:, :, None]
        )

    real = companions(j)
    peer = rotate(z["live"])
    attack = danger[row, slot // 5, :, j].copy()
    attack[row, slot, slot % 5] = 0
    alt = 5 * (slot // 5) + attack.argmax(2)
    defender = 5 * (1 - slot // 5) + j
    weight = (attack.max(2) > 0) & (best > 0)
    events = scene.events()
    with np.load(m.OUT / "popfire-local.npz") as f:
        rr, tt, s, _, _, kind, _ = f["events"].T
    ok = (s >= 0) & (kind == 3)
    events["step"] = np.sort((100 * rr[ok].astype(np.int64) + s[ok]) * 10**7 + tt[ok])

    def recent(key, code, delay):
        times = events[key]
        clock = (100 * z["r"].astype(np.int64)[:, None] + code) * 10**7 + z["t"][:, None] - delay
        ix = np.searchsorted(times, clock) - 1
        gap = (clock - times[ix.clip(min=0)]).clip(1, 999)
        return np.exp(-gap / 16) * (ix >= 0)

    def history(who, shift):
        duel = [recent("pair", 10 * who + defender, shift), recent("pair", 10 * defender + who, shift)]
        cues = [recent(key, who, shift) for key in ("shot", "give", "take", "step")]
        return np.stack(duel + cues, 2).astype("f") * weight[:, :, None]

    cur = history(alt, 0)
    late = history(alt, 32)
    wrong = history(peer[row, alt], 0)

    def make(name):
        news = {"delay": late, "wrong": wrong}.get(name, cur).copy()
        if name == "base":
            news *= 0
        if name == "nostep":
            news[:, :, 5] = 0
        if name == "shots":
            news[:, :, [0, 1, 3, 4, 5]] = 0
        if name == "duel":
            news[:, :, 2:] = 0
        return tensor(np.concatenate([x, real, rival, news], 2).astype("f"))

    return make


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    make = design(inputs, z)
    live = tensor(z["live"].astype("f"))
    y = tensor(truth(z))
    save = {k: z[k] for k in ("r", "t", "u")}
    with np.load(OLD) as f:
        for key in save:
            np.testing.assert_array_equal(f[key], z[key])
        death = {split: risk(f, split, z) for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"])}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("base", "shots", "duel", "nostep", "full", "wrong", "delay"):
            if split != "strict" and name in ("shots", "duel"):
                continue
            x = make(name)
            p = np.mean([fit(x, y, live, tr, te, s) for s in (131, 132)], 0)
            assert np.isfinite(p).all()
            save[split + "_" + name] = forecasts(p, death[split])[:, :, 0].astype("f2")
            print(split, name, round(time.monotonic() - start, 2), p[z["live"]].mean(0), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
