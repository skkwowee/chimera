"""Predict individual discharge and damage over 500 ms using cutoff-only movement and aim."""

import numpy as np
import torch
from competition16 import degrees
from history16 import DEST, OUT, development, folds, load_forecasts
from social16 import peer_index


def inputs(h):
    s = h[:, -1]
    live = s[:, :, 5] > 0
    peer = peer_index(live)
    r = np.arange(len(h))[:, None]
    i = np.arange(10)[:, None]
    j = 5 * (1 - i // 5) + np.arange(5)
    data = np.load(OUT / "pastview-local.npz")
    view = data["possible"][:, -1, i, j]
    old = data["possible"][:, -2, i, j]
    aim = np.exp(-degrees(s)[:, i, j] / 15) * live[:, j]
    near = np.exp(-np.linalg.norm(s[:, i, :3] - s[:, j, :3], axis=-1) / 800) * live[:, j]
    gun = np.load(OUT / "fireclock-local.npz")
    counts = gun["counts"]
    age = gun["age"]
    shot = counts[:, -1] > 0
    recent = np.where(age < 0, 0, np.exp(-age / 12))
    kind, ammo, reload = np.load(OUT / "readystate-local.npy")[:, -1].transpose(2, 0, 1)
    ready = (kind >= 4) & (ammo > 0) & (reload == 0)
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -1] > 0
    ray = np.load(OUT / "fineray-local.npy")[:, i, j, 0]
    step = np.load(OUT / "demosound-local.npz")["events"][:, -1, :, 1]
    loc = s[:, i, :3] + (h[:, -2, i, :3] - s[:, i, :3]) * step[:, j, 1:2] / 32
    reach = (step[:, j, 0] > 0) & (np.linalg.norm(loc - step[:, j, 3:], axis=-1) <= step[:, j, 2])
    speed = np.linalg.norm(s[:, :, :2] - h[:, -2, :, :2], axis=-1) / 125
    base = np.dstack(
        [
            np.ones_like(speed),
            s[:, :, 5] / 100,
            s[:, :, 7] / 5000,
            s[:, :, 13],
            ready,
            kind == 4,
            reload == 1,
            ammo.clip(0, 30) / 30,
            shot,
            counts[:, -1] / 6,
            recent,
            age >= 0,
            hit.any(1),
            hit.any(2),
            speed,
            speed < 0.2,
            data["flash"][:, -1] > 0,
            near.max(2),
            view.any(2),
            old.any(2),
            data["possible"][:, -1, j, i].any(2),
            aim.max(2),
            (view * aim).max(2),
            (aim * near).max(2),
            ray.any((2, 3)),
            (ray.any(3) * aim).max(2),
            reach.any(2),
            (near * shot[:, j]).max(2),
        ]
    )
    z = np.load(OUT / "finepose-local.npy", mmap_mode="r")

    def move(t):
        segment = z[:, t - 4 : t + 1] if t != -1 else z[:, -5:]
        v = np.diff(segment[..., :2], axis=1) / 31.25
        speed = np.linalg.norm(v, axis=-1).clip(0, 1.5)
        a, b = speed[:, -1], speed[:, -3]
        turn = abs((segment[:, -1, :, 3] - segment[:, -2, :, 3] + 180) % 360 - 180)
        return (
            np.dstack([a, b, a < 0.16, (a < 0.16) & (b > 0.4), (b - a).clip(0, 1), np.exp(-turn / 5)])
            * (segment[..., 5] > 0).all(1)[..., None]
        )

    now = move(-1)
    earlier = move(-5)

    def paired(v):
        return np.dstack([v * aim.max(2)[..., None], v * view.any(2)[..., None], v * shot[..., None]])

    fields = dict(base=base, now=now, prior=earlier, peer=now[r, peer], bind=paired(now), alt=paired(now[r, peer]))
    models = dict(base=[], motion=["now"], prior=["prior"], peer=["peer"], joint=["now", "bind"], swap=["now", "alt"])
    mask = np.stack(
        [
            np.concatenate([np.full(v.shape[-1], k == "base" or k in names) for k, v in fields.items()])
            for names in models.values()
        ]
    )
    return live, np.dstack(list(fields.values())).astype("f"), list(models), mask


def train(x, y, m, tr, te):
    a = x[tr]
    target = y[tr].repeat(1, len(m) // 3)
    beta = torch.zeros_like(m, requires_grad=True)
    opt = torch.optim.LBFGS([beta], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = a @ (beta * m).T
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="sum") / len(a)
            + 0.00004 * beta[:, 1:].square().sum()
        )
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return (x[te] @ (beta * m).T).sigmoid().cpu().numpy()


def main():
    torch.set_num_threads(2)
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    live, x, models, mask = inputs(h)
    gun = np.load(OUT / "nextfire-local.npy")
    assert gun.shape == live.shape
    hit = np.load(OUT / "outcomes-local.npz")["damage"]
    y = np.stack([(gun > 0) & (gun <= 32), ((hit > 0) & (hit <= 32)).any(2), (gun > 0) & (gun <= 8)], -1)
    r, i = np.where(live)
    test = r < n

    def gpu(z):
        return torch.as_tensor(z, device="cuda", dtype=torch.float32)

    a, b, m = gpu(x[r, i]), gpu(y[r, i]), gpu(mask.repeat(3, axis=0))
    for split in ("maps", "teams"):
        out = np.full((n, 10, len(models), 3), np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            u = np.flatnonzero(np.isin(r, tr))
            v = np.flatnonzero(np.isin(r, te))
            if len(v):
                out[r[v], i[v]] = train(a, b, m, u, v).reshape(len(v), len(models), 3)
        assert np.isfinite(out[r[test], i[test]]).all()
        np.savez(OUT / f"fireintent-{split}-local.npz", **{k: out[:, :, idx] for idx, k in enumerate(models)})
        print(split, flush=True)


if __name__ == "__main__":
    main()
