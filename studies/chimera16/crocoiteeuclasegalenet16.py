"""GPU outer-fold fits for round, plant and prices conditional on counts or plant."""

import numpy as np
import torch
from crocoiteeuclasegalefield16 import fields
from crocoiteeuclasejaderole16 import OUT, SPLITS, gpu, load, m, terms

FILE = OUT / "crocoiteeuclasegalenet-local.npz"


def target(b, z):
    s = b["s"]
    lag = z["plant"][s] - z["t"][s]
    assert (lag > 0).all()
    return lag <= 12 * 64


def tensor(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float64)


def train(b, plant, design, split):
    size = b["alive"].reshape(-1, 2, 5).sum(2)
    lost = b["y"].any(2).reshape(-1, 2, 5).sum(2)
    count = terms(size, lost, b["state"][:, 0], "count")
    train = b[split + "_tr"]
    test = b[split + "_te"]
    assert not (train & test).any() and (test.sum(0) == 1).all()
    labels = {"direct": count[:, :0], "plant": count[:, :0], "count": count, "price": plant[:, None]}
    out = {k + "_" + task: np.zeros((len(plant), 1 + v.shape[1])) for k in design for task, v in labels.items()}
    for a in range(0, len(train), 12):
        tr = train[a : a + 12]
        te = test[a : a + 12]
        st = np.stack([m.transform(b["state"], t)[1](b["state"]) for t in tr])
        w = tensor(tr[:, :, None])
        state = tensor(st)
        for key, v in design.items():
            for task, extra in labels.items():
                y = plant if task == "plant" else b["win"]
                mat = 4 * np.c_[v, extra]
                x = torch.cat([state, tensor(mat)[None].expand(len(tr), -1, -1)], 2)
                beta = gpu(x, tensor(y)[None, :, None], w).cpu().numpy()
                if key in ("team", "bare") and a == 0:
                    ref = m.logistic(np.c_[st[0], mat][tr[0]], y[tr[0]], penalty=120)
                    np.testing.assert_allclose(beta[0], ref, atol=2e-6)
                p = out[key + "_" + task]
                j = st.shape[2] + v.shape[1]
                for i, u in enumerate(te):
                    p[u, 0] = np.c_[st[i, u], 4 * v[u]] @ beta[i, :j]
                    p[u, 1:] = 4 * beta[i, j:]
    return out


def main():
    b, z, d, plan = load()
    design = fields(b, z)
    plant = target(b, z)
    print("plant", plant.sum())
    out = {}
    for split in SPLITS:
        out.update({split + "_" + k: v for k, v in train(b, plant, design, split).items()})
        print(split, torch.cuda.max_memory_allocated())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
