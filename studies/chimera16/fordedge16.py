"""Fixed directed attention from cutoff events and linear motion.

Each living receiver pulls four channels from living senders. These are
targets, threats, allies near a crossfire and opposing cue emitters.
Smokes and flashes are estimated. Hearing weights are distance kernels
on emitter events. Neither actual perception nor future movement is
known. Reverse changes the projected rays only. Quiet drops the cue
channel only. Wrong cycles the senders among living teammates. Pooled
keeps each row mass and side but discards which sender supplied it.
All controls retain original per-actor inputs and team sums.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from deltagrid16 import OPP, read
from gapfresh16 import rotate
from history16 import OUT
from reefhelp16 import flash

CHANNELS = ("target", "threat", "crossfire", "cue")
MODELS = ("press", "wrong", "pooledge", "reverse", "quiet")


def weights(z, x, load, delay, reverse=False):
    live = z["live"]
    valid = live[:, :, None] & live[:, None, :]
    opp = valid & OPP
    friends = valid & ~OPP & ~np.eye(10, dtype=bool)
    ray = z["wall"][:, 1] & ~z["screen"][:, 1] & ~flash(z)[:, :, None]
    a, b = (2, 3) if reverse else (0, 1)
    sight = np.maximum(ray, 0.62 * z["line"][:, a] + 0.26 * z["line"][:, b])
    aiming = np.exp(-degrees(x) / 19)
    readiness = np.where(load, 0.30 + 0.70 * np.exp(-delay.astype(float) / 18), 0.12)
    target = opp * sight * (0.10 + 0.90 * aiming) * readiness[:, :, None]
    threat = target.transpose(0, 2, 1)
    # Ally covering the threat to me or aiming through my lane.
    cross = friends * ((threat + 0.55 * target) @ threat)
    pos = x[:, :, :3]
    dist = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=-1)
    cue = np.minimum(z["emit"][:, 1] + 0.4 * z["emit"][:, 0], 1)
    shot = cue[:, None, :, 0] * np.exp(-dist / 1150)
    step = cue[:, None, :, 1] * np.exp(-dist / 390)
    hurt = (z["damage"][:, 1] > 0).transpose(0, 2, 1)
    turn = np.exp(-degrees(z["x"][:, 1]) / 19) < aiming
    activity = opp * (shot + step + hurt) * (0.3 + 0.4 * turn + 0.3 * aiming)
    edge = np.stack([target, threat, cross, activity], axis=1).astype("f")
    return edge / (0.25 + edge.sum(-1, keepdims=True))


def graph(z, key):
    if key == "reverse":
        return z["reverse"]
    edge = z["press"]
    if key == "wrong":
        live = z["live"]
        peer = np.where(live, rotate(live), np.arange(10))
        return np.take_along_axis(edge, peer[:, None, None, :], axis=3)
    if key == "pooledge":
        live = z["live"]
        pool = live[:, None, None, :] & np.stack([OPP, OPP, ~OPP & ~np.eye(10, dtype=bool), OPP])[None]
        return (pool * edge.sum(-1, keepdims=True) / pool.sum(-1, keepdims=True).clip(min=1)).astype("f")
    if key == "quiet":
        out = edge.copy()
        out[:, 3] = 0
        return out
    assert key == "press"
    return edge


def main():
    z = read()
    x = z["x"][:, -1]
    with np.load(OUT / "estuarygun-local.npz") as f:
        for k in ["r", "tick"]:
            np.testing.assert_array_equal(f[k], z[k])
        for key in ["press", "reverse"]:
            z[key] = weights(z, x, f["loaded"], f["wait"], key == "reverse")
    np.savez(OUT / "fordedge-local.npz", **{k: z[k] for k in ("r", "tick", "press", "reverse")})
    rows = []
    live = z["live"]
    valid = live[:, :, None] & live[:, None, :]
    for key in MODELS:
        q = graph(z, key)
        assert np.isfinite(q).all() and not (q * ~valid[:, None]).any()
        if key in ("wrong", "pooledge"):
            np.testing.assert_allclose(q.sum(-1), z["press"].sum(-1), atol=1e-6)
        for j, name in enumerate(CHANNELS):
            a = q[:, j][live]
            b = z["press"][:, j][live]
            rows.append(
                dict(
                    model=key,
                    channel=name,
                    live=len(a),
                    active=(a.sum(1) > 0).sum(),
                    multiple=((a > 0).sum(1) > 1).sum(),
                    mass=a.sum(1).mean(),
                    difference=np.abs(a - b).sum(1).mean(),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "fordedge.csv", index=False, float_format="%.8f")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
