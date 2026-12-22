"""Danburite. Reactions of every living player after early cue reports.

Augment Fight with slot-specific motion and heading relative to each
enemy emitting a shot or step during ticks -31..-16. Estimate bearing
and range from positions at -16. Compare yaw then and now towards the
fixed source and response across that last quarter second. Veto intervals
with a live ally emitting the same kind in nominal range. Additional
features use current clear opposing rays and personal HP loss. These are
spectator proxies. A ray is not recognition. A report is not hearing.
Restrict both endpoints to players still alive at read. Short fits for all
variants. Primary strict first Brier of first untraded victim at 2..8s,
against refitting after removing the extra sound-response blocks.
"""

import time

import numpy as np
from danburitefight16 import Fight, decode, objective, target
from danburitenet16 import FILE, OUT, SEEDS, SPLIT, add, fit, input_data, load, prepare, tensor, torch
from gapfresh16 import rotate

MAIN = ("react", "visual")
TEST = ("step", "gun", "copy", "late", "empty", "sound", "start")


def path(s, k):
    return OUT / f"danburitesense-{s}-{k}-local.npz"


def design(z, u):
    x = z["pos"][u]
    n = len(x)
    old = x[:, 1]
    now = x[:, 2]
    live = now[..., 5] > 0
    row = np.arange(n)[:, None]
    side = np.arange(10) // 5
    friend = side[:, None] == side
    delta = old[:, None, :, :3] - old[:, :, None, :3]
    distance = np.linalg.norm(delta, axis=3)
    unit = delta[..., :2] / np.linalg.norm(delta[..., :2], axis=3).clip(1)[..., None]
    available = live[:, :, None] & live[:, None, :]

    def aim(frame):
        yaw = np.deg2rad(x[:, frame, :, 3])
        return (unit * np.stack([np.cos(yaw), np.sin(yaw)], 2)[:, :, None]).sum(-1)

    a, c, t = aim(1), aim(2), aim(0)
    velocity = now[..., :2] - old[..., :2]
    advance = (velocity[:, :, None] * unit).sum(-1) / 64
    early = ((old[..., :2] - x[:, 0, :, :2])[:, :, None] * unit).sum(-1) / 64
    light, smoke, align = np.moveaxis(z["matrix"][u, :, :, :, 0].astype("f"), -1, 0)
    clear = light * (1 - smoke)

    def panel(x):
        p = np.zeros((n, 10, 10), "f")
        p[:, :5, 5:] = x[:, 0]
        p[:, 5:, :5] = x[:, 1]
        return p

    screen = panel(clear * (align > 0.06))
    danger = panel(clear * align).swapaxes(1, 2)
    exposed = (now[..., 14] > 0)[:, :, None]
    impact = ((old[..., 5] - now[..., 5]) / 100)[:, :, None]

    def block(mask, first=False):
        before, after, move = (t, a, early) if first else (a, c, advance)

        def peak(v):
            return (v * mask).max(2)

        return np.stack(
            [
                mask.sum(2),
                peak(np.exp(-distance / 750)),
                peak(after),
                peak(before),
                peak(after - before),
                peak(before - after),
                peak(move),
                peak(-move),
                peak(screen),
                peak(danger),
                peak(danger * (after - before)),
                peak(exposed),
                peak(impact),
            ],
            2,
        )

    visual = block((screen > 0) & available)
    with np.load(OUT / "popfire-local.npz") as f:
        r, clock, i, _, gun, kind, _ = f["events"].astype("i8").T
    at = (z["r"][u, None].astype("i8") * 10 + z["order"][u]) * 10**7 + z["tick"][u, None]
    earlier = []
    later = []
    before = []
    for use, radius in [((kind == 2) & (gun == 1), 2000), (kind == 3, 1100)]:
        valid = use & (i >= 0)
        seq = np.sort((r[valid] * 10 + i[valid]) * 10**7 + clock[valid])
        for tick, collection in [(-16, earlier), (0, later)]:
            reports = np.searchsorted(seq, at + tick + 1) > np.searchsorted(seq, at + tick - 15)
            nearby = (distance < radius) & available & reports[:, None, :]
            possible = (nearby & ~friend) & ~(nearby & friend).any(2, keepdims=True)
            collection.append(block(possible))
            if tick == -16:
                before.append(block(possible, True))

    def transform(k):
        shots, steps = before if k == "start" else later if k == "late" else earlier
        v = visual
        if k == "copy":
            shots, steps = [arr[row, rotate(live)] for arr in (shots, steps)]
        if k in ("visual", "empty", "step"):
            shots = shots * 0
        if k in ("visual", "empty", "gun"):
            steps = steps * 0
        if k in ("sound", "empty"):
            v = v * 0
        fields = np.concatenate([v, shots, steps], 2) * live[..., None]
        return tensor(fields[row, z["order"][u]].astype("f"))

    return transform


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = add(load())
    with np.load(FILE) as f:
        bank = dict(f)
    u = bank["u"]
    goal = tensor(target(bank).astype("f"))
    x, e = input_data(z, u, "reply", prepare(z, "squad"))
    extra = design(z, u)
    Fight.kind = "reply"
    for k in MAIN + TEST:
        args = (x, torch.cat([e, extra(k)], -1), goal)
        for s in SPLIT if k in MAIN else ("strict",):
            start = time.monotonic()
            q = torch.stack([fit(args, z[s][..., u], "short", seed, Fight, objective, decode) for seed in SEEDS]).mean(
                0
            )
            q = q.cpu().numpy()
            assert np.isfinite(q).all() and q.min() >= 0 and q.max() <= 1.000001
            np.testing.assert_allclose(q[:, :24].sum(1), 1.0, atol=2.0e-6)
            late = (q[:, 76:96] - q[:, 116:136]).reshape(-1, 2, 10).sum(1)
            np.savez(path(s, k), u=u, pred=np.c_[q[:, :24], q[:, 48:52], late])
            print(s, k, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
