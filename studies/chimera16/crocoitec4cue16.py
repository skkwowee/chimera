"""Distinguish emitter activity from cues near a potential listener.
Use current range and emitter reach to either site. No measured
hearing or historical sound simulation. Hold distance features fixed.
"""

import time

import numpy as np
from crocoiteaidnet16 import design
from crocoitec4move16 import ROOT, development, fit, future, g, inputs, reach, rotate, sample, tensor, torch

FILE = ROOT / "crocoitec4cue-listen-local.npz"


def cues(d, z):
    base = inputs(d, z)("full").cpu().numpy()
    older = design(z)("older").cpu().numpy().reshape(len(base), 5, 5, -1)
    old = np.concatenate([older[:, :, :, -16:-8].max(2), older[:, :, :, -8:].max(1)], 1)
    pos = z["x"][:, 2, :, :3]
    dist = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=3)
    live = z["live"]
    enemy = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    possible = enemy & live[:, None, :] & live[:, :, None]
    presence = base[:, :, :, 21]
    near = possible * np.exp(-dist / 900)
    peer = rotate(live)
    row = np.arange(len(base))[:, None]

    def make(mode):
        x = base.copy()
        v = x[:, :, 0, 13:21].copy()
        if mode == "older":
            v = old.copy()
        if mode == "wrong":
            v = v[row, peer]
        if mode == "oldself":
            x[:, :, :, 13:21] = old[:, :, None]
        if mode == "nostep":
            x[:, :, :, 19:21] = 0
        if mode == "nofire":
            x[:, :, :, 13:15] = 0
        if mode == "silent":
            x[:, :, :, [13, 14, 19, 20]] = 0
        if mode in ("self", "oldself", "nostep", "nofire", "silent"):
            v *= 0
        shot = near * v[:, None, :, 0]
        step = near * (dist <= 1100) * v[:, None, :, 6]
        if mode == "noenemyshot":
            shot *= 0
        if mode == "noenemystep":
            step *= 0
        channels = []
        for h in (near, shot, step):
            channels.extend(
                [np.broadcast_to(h.max(2)[:, :, None], presence.shape), (h[:, :, :, None] * presence[:, None]).max(2)]
            )
        return tensor(np.concatenate([x, np.stack(channels, 3)], 3).astype("f"))

    return make


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    make = cues(d, z)
    v, alive = future(d, z)
    now = reach(d, z, z["x"][:, 2])
    y = tensor(np.stack([v, v > 0.6, (v > now + 0.08) & alive[:, :, None]], 3).astype("f"))
    save = {k: z[k] for k in ("r", "t", "i", "j")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in (
            "self",
            "full",
            "wrong",
            "older",
            "oldself",
            "nostep",
            "nofire",
            "silent",
            "noenemyshot",
            "noenemystep",
        ):
            if split != "strict" and mode not in ("self", "full", "wrong", "nostep", "nofire"):
                continue
            x = make(mode)
            save[split + "_" + mode] = np.mean([fit(x, y, tr, te, seed) for seed in (401, 402)], 0)
            print(split, mode, round(time.monotonic() - start, 2), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
