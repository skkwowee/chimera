"""First teammate gun damage on a defender before that defender damages the carrier."""

import numpy as np
from crocoiteeuclasekitepair16 import OUT, SPLITS, features, fit, load, torch

FILE = OUT / "crocoiteeuclasekitelane-local.npz"


def main():
    z, y, sight, d = load()
    base = features(z, sight)
    signal = base["full"][:, :, base["direct"].shape[2] :]
    r, j = np.where(z["x"][:, 3, 5:, 5] > 0)
    label = y["support"][r, j, None]
    assert y["support"].sum() == label.sum()
    fields = {}
    # Support channels are peak aim, summed aim, proximity, reverse aim, then two interactions.
    for name, ids in dict(
        near=[2], aim=[0, 1], reverse=[3], both=[0, 1, 2], add=[0, 1, 2, 3], full=list(range(6))
    ).items():
        fields[name] = np.dstack([base["direct"], signal[:, :, ids]])
    out = dict(r=r, j=j, label=label[:, 0])
    print(len(r), label.sum())
    for split in SPLITS:
        tr = y[split + "_tr"][:, r]
        te = y[split + "_te"][:, r]
        for key, v in fields.items():
            out[split + "_" + key] = fit(
                v[r, j, None, :],
                np.ones_like(label),
                label,
                tr,
                te,
                penalty=6,
                iterations=50,
                limit=0.75,
                independent=True,
            )[:, 0]
        print(split, torch.cuda.max_memory_allocated())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
