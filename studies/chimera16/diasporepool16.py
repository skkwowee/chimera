"""Diaspore. Forecast casualty swings with weapons and attack clocks.

Keep Chrysoberyl's two-kill model on every preplant development pause.
Read each player's current gun, loaded state, attack delays, recoil,
recent changes, helmet and scope. Compare an equal-width zero block,
an older observation and rotating assignments within live teammates.
Timers are observational offsets under the Zoisite convention and do
not prove the next instant a gun can fire. Spectator information only.
Primary first sustained gain Brier vs blank.
"""

import numpy as np
from cassiteritenet16 import design as prior
from chrysoberylpool16 import OUT, Link, decode, objective, run, target, torch
from clinozoisitearm16 import FAMILY
from diasporebank16 import FILE
from gapfresh16 import rotate
from petalitenet16 import tensor

MAIN = ("kit", "empty", "direct")
TEST = ("peer", "stale", "nofamily", "noclock", "noscope", "veil", "still", "silent")
FAMILIES = (
    *FAMILY[:4],
    (*FAMILY[4], "sg 553", "scar-20", "g3sg1"),
    *FAMILY[5:7],
    (*FAMILY[7], "mp5-sd", "p90", "ump-45", "pp-bizon", "sawed-off", "negev", "m249"),
)


def path(s, k):
    return OUT / f"diasporepool-{s}-{k}-local.npz"


def loadkit(z, b):
    if "gun_bank" not in z:
        with np.load(FILE) as f:
            np.testing.assert_array_equal(f["u"], b["u"])
            np.testing.assert_array_equal(f["tick"], z["tick"][b["u"]])
            np.testing.assert_array_equal(f["r"], z["r"][b["u"]])
            x = f["x"]
            name = f["names"][f["code"]]
        family = np.stack([np.isin(name, g) for g in FAMILIES], -1)
        live = b["live"]
        np.testing.assert_array_equal(x[:, 2, :, 10].clip(0) > 0, live)
        z["gun_bank"] = x, name, family
    return z["gun_bank"]


def equipment(z, b, k):
    x, name, family = loadkit(z, b)
    at = 0 if k == "stale" else 2
    now = x[:, at]
    old = x[:, max(at - 1, 0)]
    live = b["live"]
    gun = family[:, at]
    loaded = gun.any(-1) & (now[..., 8] > 0) & (now[..., 9] == 0)
    primary = now[..., 3] * 0.5 - now[..., 0] * 64
    switch = (now[..., 4] - now[..., 0]) * 64
    age = 32 if k == "stale" else 0
    remain = (np.maximum(primary, switch) - age).clip(0, 128)
    prev = name[:, max(at - 1, 0)]
    changed = prev != name[:, at]

    def pack(*fields):
        return np.stack(fields, -1).astype("f")

    load = pack(
        loaded,
        now[..., 9] > 0,
        loaded & (now[..., 8] <= 3),
        now[..., 8].clip(0, 35) / 35,
        now[..., 14] > 0,
        now[..., 11] > 0,
    )
    timer = pack(
        remain / 64,
        loaded & (remain > 2),
        loaded & (remain > 12),
        loaded & (remain > 32),
        loaded * np.exp(-remain / 6),
        changed,
        (switch - age) > 0,
        now[..., 1].clip(0, 12) / 12,
        now[..., 2].clip(0, 1),
        now[..., 5].clip(0, 12) / 12,
        now[..., 7].clip(0, 1),
        now[..., 1] > old[..., 1],
    )
    scope = pack(
        now[..., 13] > 0,
        (now[..., 13] > 0) & (old[..., 13] == 0),
        (now[..., 13] == 0) & (old[..., 13] > 0),
        gun[..., 0] & (now[..., 13] > 0),
    )
    if k == "nofamily":
        gun = gun * 0
        scope[..., 3] = 0
    if k == "noclock":
        timer *= 0
    if k == "noscope":
        scope *= 0
    extra = np.concatenate([gun, load, timer, scope], -1).astype("f") * live[..., None]
    if k == "peer":
        extra = extra[np.arange(len(x))[:, None], rotate(live)]
    if k == "empty":
        extra *= 0
    assert np.isfinite(extra).all()
    return extra.reshape(len(x), 2, 5, -1)


def design(z, b, k):
    x, e = prior(z, b, k if k in ("still", "silent", "veil", "rotate", "inactive", "alone") else "line")
    add = tensor(equipment(z, b, k))
    other = add.flip(1)[:, :, None].expand(-1, -1, 5, -1, -1) * e[..., -1:]
    return torch.cat([x, add], -1), torch.cat([e[..., :-1], other, e[..., -1:]], -1)


def output(b, s, k, q):
    assert q[..., :14].reshape(len(q), 7, 2).sum(-1).max() <= 1.00001
    assert (q[:, 4:6] <= q[:, :2] + 1.0e-5).all()
    np.savez_compressed(path(s, k), u=b["u"], pred=np.rint(q * 65535).astype("u2"))


if __name__ == "__main__":
    run(Link, target, objective, decode, MAIN, TEST, design, output, short=True)
