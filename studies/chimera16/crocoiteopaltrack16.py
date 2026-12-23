"""Spectator only. Apparent body alignment and lateral movement,
including observer turns versus target motion with a held crosshair.
These proxies do not simulate hit registration or recoil."""

import numpy as np
from crocoiteirispersonal16 import forward
from crocoiteriposteupdate16 import ROOT, context, development, edges, fit, g, rotate, sample, targets, torch, update

FILE = ROOT / "crocoiteopaltrack-duel-local.npz"


def features(z, s):
    p, w = edges()
    now = z["x"][s, 8]
    prev = z["x"][s, 7]
    live = now[:, :, 5] > 0
    index = np.arange(len(s))[:, None]
    perm = rotate(live)

    def gaze(x):
        return forward(x[:, :, 3:5].reshape(-1, 2)).reshape(len(s), 10, 3)

    current = gaze(now)
    prior = gaze(prev)
    wrong = current[index, perm]

    def point(x, height, duck):
        pos = x[:, :, :3].copy()
        pos[:, :, 2] += height - duck * x[:, :, 11]
        return pos

    def norm(x):
        return np.linalg.norm(x, axis=2).clip(1e-5)

    def directional(a, b, aim):
        eye = point(now, 64, 18)[:, a]
        head = point(now, 64, 18)[:, b] - eye
        body = point(now, 45, 14)[:, b] - eye
        ray = aim[:, a]

        def miss(v):
            return norm(v - ray * (v * ray).sum(2)[:, :, None].clip(0))

        visible = z["view"][s[:, None], 7, a, b] & (now[:, a, 14] <= 0)

        def clearance(ray):
            gap = (body * ray).sum(2).clip(0)
            return np.exp(-norm(body - ray * gap[:, :, None]) / 32)

        tight = np.exp(-miss(head) / 12)
        torso = clearance(ray)
        old = clearance(prior[:, a])
        motion = now[:, :, :3] - prev[:, :, :3]
        delta = motion[:, b] - motion[:, a]
        lateral = norm(np.cross(delta, body)) / norm(body)
        speed = norm(motion[:, a])
        drift = np.exp(-speed / 10)
        lock = np.exp(-lateral / 12)
        fields = [
            tight,
            torso,
            visible * tight,
            visible * torso,
            old,
            visible * (torso - old),
            drift,
            lock,
            visible * torso * drift,
            visible * torso * lock,
        ]
        return np.stack(fields, 2)

    def make(aim):
        return np.concatenate([directional(p, w, aim), directional(w, p, aim)], 2)

    return make(current), make(wrong)


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    b, make = update(z, targets(z), 32)
    s = b["s"]
    board = context(z, b)
    base = make("full")
    actual, wrong = features(z, s)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("zero", "track", "aim", "speed", "wrong"):
            extra = wrong.copy() if mode == "wrong" else actual.copy()
            if mode == "zero":
                extra *= 0
            if mode == "aim":
                extra.reshape(len(s), 50, 2, 10)[:, :, :, 4:] = 0
            if mode == "speed":
                extra.reshape(len(s), 50, 2, 10)[:, :, :, :6] = 0
                extra.reshape(len(s), 50, 2, 10)[:, :, :, 8:] = 0
            x = np.concatenate([base, extra], 2).astype("f")
            b[split + "_" + mode] = fit(x, board, b, tr[:, s], te[:, s], 487, "local")
            print(split, mode, flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
