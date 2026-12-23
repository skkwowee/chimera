"""Crocoite fire. Can pre-miss gun event recency help over existing cues?
Three roles and same-team means across all living players, two decays.
The delay control ends 32 ticks earlier. Rotations preserve team means.
"""

import time

import numpy as np
from crocoitefirenet16 import (
    LAW,
    ROOT,
    development,
    enrich,
    fit,
    g,
    k,
    labels,
    law,
    prepare,
    reports,
    rotate,
    tensor,
    torch,
)

FILE = ROOT / "crocoitefirepulse-roles-local.npz"


def pulses(z, data):
    c = k.events()
    i = data["ix"]
    live = z["live"][i]
    peer = rotate(live)
    rows = np.arange(len(i))
    at = (100 * z["r"][i, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][i, None] - 1

    def make(name):
        now = at - (32 if name == "delay" else 0)
        cols = []
        for key in ("take", "give", "shot"):
            log = c[key]
            pos = np.searchsorted(log, now, side="right") - 1
            age = np.where(pos < 0, 999, now - log[pos.clip(0)]).clip(0, 999)
            for decay in (6, 24):
                v = np.exp(-age / decay) * live
                if name == "base" or (name == "hit" and key == "shot") or (name == "shot" and key != "shot"):
                    v *= 0
                cols.append(v)
        p = np.stack(cols, 2)
        team = p.reshape(len(i), 2, 5, -1).sum(2) / live.reshape(len(i), 2, 5).sum(2).clip(1)[:, :, None]
        parts = [team.reshape(len(i), -1)]
        for role in ("player", "helper", "rival"):
            u = data[role]
            if name == "wrong":
                u = peer[rows, u]
            parts.append(p[rows, u] if name != "team" else np.zeros_like(p[rows, u]))
        return tensor(np.concatenate(parts, 1).astype("f"))

    return make


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    inputs, z = prepare()
    data, make = enrich(inputs, z)
    extra = pulses(z, data)
    y, state, a, b = labels(z, data)
    d = development()[0]
    save = {key: z[key] for key in ("r", "t", "u")}
    save.update(data)
    ix = data["ix"]
    with np.load(LAW) as f:
        for key in ("r", "t", "u"):
            np.testing.assert_array_equal(f[key], z[key])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            mass = law(f, split, data)
            for name in ("full", "wrong", "delay", "base", "hit", "shot", "team"):
                if split != "strict" and name in ("wrong", "delay", "shot", "team"):
                    continue
                x = torch.cat([make("weapons"), extra(name)], 1)
                shot, _, _ = reports(z, data, "full")
                hit = np.eye(9)[y]
                target = tensor(
                    np.concatenate(
                        [
                            hit[:, None],
                            np.eye(9)[shot, None],
                            np.eye(9)[shot, :, None] * hit[:, None],
                            np.eye(4)[state, :, None] * hit[:, None],
                        ],
                        1,
                    ).astype("f")
                )
                p = np.mean([fit(x, target, None, tr[:, ix], te[:, ix], seed) for seed in (321, 322, 323)], 0)
                q = (p[:, 2:11] * p[:, 1, :, None]).sum(1)
                np.testing.assert_allclose(q.sum(1), 1, atol=2e-6)
                save[split + "_" + name] = q
                if name in ("full", "base"):
                    prefix = split + ("_" if name == "full" else "_bare")
                    save[prefix + "direct"] = p[:, 0]
                    save[prefix + "report"] = p[:, 1]
                    save[prefix + "conditional"] = p[:, 11:]
                    save[prefix + "survival"] = (p[:, 11:] * mass[:, :, None]).sum(1)
                    save[prefix + "given"] = p[:, 2:11]
                print(split, name, round(time.monotonic() - start, 2), ((q - hit) ** 2).sum(1).mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
