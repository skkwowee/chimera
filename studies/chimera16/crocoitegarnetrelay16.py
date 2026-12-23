"""Spectator only. Historical sightlines conditional on survival to feed.
Hold recipient location fixed while replacing the bearing."""

import numpy as np
from crocoitecostnet16 import rotate
from crocoiteglancehistory16 import FILE as HISTORY
from crocoiteirispersonal16 import FILE as SELF
from crocoiteirispersonal16 import ROOT, base, development, fit, forward, g, sample, torch, visual

FILE = ROOT / "crocoitegarnetrelay-history-local.npz"


def history(z, a):
    s, q, w = a["s"], a["q"], a["w"]
    n = len(s)
    pose = z["x"][s, 8]
    with np.load(HISTORY) as f:
        selected = np.searchsorted(f["s"], s)
        np.testing.assert_array_equal(f["s"][selected], s)
        index = np.full(len(f["s"]), -1)
        index[selected] = np.arange(n)
        use = index[f["q"]] >= 0
        i = index[f["q"][use]]
        src = f["w"][use]
        assert f["own_seen"][use].all()
        lag = f["own_lag"][use]
        loc = f["own_loc"][use]
        wrong = f["own_wrong"][use]
    perm = rotate(pose[:, :, 5] > 0)

    def fields(observer, point, old=False, ally=False):
        target = pose[i, observer]
        diff = point - target[:, :3]
        gap = np.linalg.norm(diff, axis=1).clip(1)
        yaw = z["x"][s[i], 4, observer, 3:5] if old else target[:, 3:5]
        if old == "peer":
            yaw = pose[i, perm[i, observer], 3:5]
        dot = (forward(yaw) * diff).sum(1) / gap
        aim = np.exp(-np.degrees(np.arccos(dot.clip(-1, 1))) / 15)
        near = np.exp(-gap / 650)
        fresh = np.exp(-lag / 128)
        x = np.stack([fresh, near, aim, near * aim, fresh * near, fresh * aim], 1)
        out = np.zeros((n, 10, 6))
        np.maximum.at(out, (i, observer), x)
        if ally:
            return out
        return out[q, w]

    current = fields(src, loc)
    a["memory"] = current[:, 0] > 0
    out = dict(own=current)
    # Potential relay to every live teammate, without confirmed communication.
    for name, point, mode in (
        ("current", loc, False),
        ("early", loc, True),
        ("peer", loc, "peer"),
        ("wrong", wrong, False),
    ):
        team = np.zeros((n, 10, 6))
        for k in range(1, 5):
            team = np.maximum(team, fields(src // 5 * 5 + (src + k) % 5, point, mode, True))
        out[name] = team[q, w]
    a["ally"] = out["current"][:, 0] > 0
    out["distance"] = out["current"] * np.array([1, 1, 0, 0, 1, 0])
    out["none"] = out["current"] * 0
    return out


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, pub, self_ = base(z, d)
    visual_fields, hidden = visual(z, a)
    u = a["u"]
    with np.load(SELF) as f:
        np.testing.assert_array_equal(u, f["u"])
    h = history(z, a)
    print(a["memory"].sum(), a["ally"].sum(), (a["memory"] & ~a["seen"]).sum(), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("none", "distance", "current", "early", "peer", "wrong"):
            v = np.c_[pub, self_, visual_fields["vision"], hidden, h["own"], h[mode]]
            a[split + "_" + mode] = fit(v.astype("f"), a["y"], tr[:, u], te[:, u], 371, True).sum(0)
        print(split, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
