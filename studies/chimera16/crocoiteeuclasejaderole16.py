"""Fold-local player values with observed casualty and deterministic direct heads."""

import numpy as np
import torch
from crocoiteeuclaseagatecover16 import ACTION, signals
from crocoiteeuclaseagateprice16 import OUT, SPLITS, load, m, terms

FILE = OUT / "crocoiteeuclasejaderole-local.npz"


def roles(b, z):
    live = b["alive"]
    u = z["x"][b["s"], 4]
    dist = np.linalg.norm(u[:, :, None, :3] - u[:, None, :, :3], axis=-1)
    same = np.arange(10)[:, None] // 5 == np.arange(10) // 5
    link = np.exp(-dist / 1600) * live[:, None, :] * (1 - np.eye(10))
    ally = link * same
    rival = link * ~same
    near = rival.max(2)
    help0 = ally.max(2)
    mass = ally.sum(2) - rival.sum(2)
    # Leave-one-player contribution to friendly local superiority.
    pressure = near * mass
    back = (ally * near[:, None, :]).sum(2)
    cross = (rival * near[:, None, :]).sum(2)
    with np.load(ACTION) as f:
        base = f["base"]
        cue = f["recent"]
        past = f["past"]
        vision = f["geometry"]
    kit = np.dstack([u[:, :, 5] / 100, u[:, :, 6] / 100, u[:, :, 7] / 4500])
    act = signals(b, z)["blend"].reshape(-1, 2, 5, 5)
    out = act.max(3).reshape(-1, 10)
    inc = act.max(2)[:, ::-1].reshape(-1, 10)
    contact = np.dstack([out, inc, out * inc, base[:, :, 12], vision[:, :, 1], vision[:, :, 6], base[:, :, 10]])
    motion = base[:, :, :7]
    site = np.dstack([near, help0, pressure, back, cross])
    feats = dict(
        near=near[:, :, None],
        mass=mass[:, :, None],
        pressure=pressure[:, :, None],
        site=site,
        kit=kit,
        contact=contact,
        motion=motion,
        cue=cue,
        past=past,
        rich=np.dstack([site, kit, contact, motion, cue]),
    )
    # A deterministic proxy for relative exposure, not a fitted death probability.
    exposure = live * (0.1 + near**4 + inc + 0.4 * out)
    weights = exposure.reshape(-1, 2, 5)
    weights = weights / weights.sum(2, keepdims=True)

    def center(v):
        h = v.reshape(len(v), 2, 5, -1)
        a = live.reshape(-1, 2, 5, 1)
        return ((h - (a * h).sum(2, keepdims=True) / a.sum(2, keepdims=True)) * a).reshape(v.shape)

    return {
        k: center(v.astype(float)) * np.where(np.arange(10) < 5, -1, 1)[None, :, None] for k, v in feats.items()
    }, weights.reshape(-1, 10)


def gpu(x, y, w):
    reg = torch.eye(x.shape[-1], device=x.device, dtype=x.dtype) * 120
    reg[0, 0] = 0
    beta = torch.zeros((*x.shape[::2], 1), device=x.device, dtype=x.dtype)
    for _ in range(12):
        p = torch.sigmoid(x @ beta)
        g = x.transpose(1, 2) @ (w * (p - y)) + reg @ beta
        h = x.transpose(1, 2) @ (w * p * (1 - p) * x) + reg
        beta -= torch.linalg.solve_ex(h, g)[0]
    assert g.abs().max().item() < 1e-5
    return beta.squeeze(-1)


def train(b, split, feats, proxy):
    lost = b["y"].any(2)
    count = terms(b["alive"].reshape(-1, 2, 5).sum(2), lost.reshape(-1, 2, 5).sum(2), b["state"][:, 0], "count")

    def tensor(x):
        return torch.as_tensor(x, device="cuda", dtype=torch.float64)

    y = tensor(b["win"])[None, :, None]
    values = {"base": count, "bare": count[:, :0]}
    for k, v in feats.items():
        values[k] = np.c_[count, np.einsum("ij,ijk->ik", lost, v)]
        values["direct_" + k] = np.einsum("ij,ijk->ik", proxy, v)
    output = {k: np.zeros((len(lost), 1 + x.shape[1])) for k, x in values.items()}
    train = b[split + "_tr"]
    test = b[split + "_te"]
    assert (test.sum(0) == 1).all() and not (train & test).any()
    for a in range(0, len(train), 12):
        tr = train[a : a + 12]
        te = test[a : a + 12]
        st = np.stack([m.transform(b["state"], t)[1](b["state"]) for t in tr])
        state = tensor(st)
        w = tensor(tr[:, :, None])
        for key, v in values.items():
            x = torch.cat([state, tensor(4 * v)[None].expand(len(tr), -1, -1)], 2)
            beta = gpu(x, y, w).cpu().numpy()
            if a == 0 and key in ("rich", "base", "direct_near"):
                ref = m.logistic(np.c_[st[0], 4 * v][tr[0]], b["win"][tr[0]], penalty=120)
                np.testing.assert_allclose(beta[0], ref, atol=1e-6)
            for i, idx in enumerate(te):
                j = st.shape[2]
                output[key][idx, 0] = st[i, idx] @ beta[i, :j]
                output[key][idx, 1:] = 4 * beta[i, j:]
    return output


def main():
    b, z, _, _ = load()
    feats, proxy = roles(b, z)
    out = {}
    for split in SPLITS:
        data = train(b, split, feats, proxy)
        out.update({split + "_" + k: v for k, v in data.items()})
        print(split, torch.cuda.max_memory_allocated())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
