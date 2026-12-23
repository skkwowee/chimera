"""Fit branch prices and paired equipment effects on the outer training folds."""

import numpy as np
from crocoiteeuclasejaderole16 import gpu
from crocoiteeuclaseopalinerace16 import m, order, spread, truth
from crocoiteeuclasepearlnet16 import SPLITS, load, path, torch


def main():
    b, _, _, _ = load()
    label, _, valid = truth(b)
    victim, gun = order(b)[:2]
    with np.load(path("data")) as a:
        q, i, j = a["q"], a["i"], a["j"]
    with np.load(path("value")) as f:
        features = dict(f)
    observed = np.isin(label, [3, 7])
    lookup = np.full((len(label), 10, 10), -1)
    lookup[q, i, j] = np.arange(len(q))
    actual = lookup[np.arange(len(label)), victim[:, 0], gun[:, 0]]
    assert (actual[observed] >= 0).all()
    branch = np.eye(11)[:, 1:]
    site = spread()

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float64, device="cuda")

    out = {}
    for split in SPLITS:
        k = split + "_"
        train = b[k + "tr"] & valid
        test = b[k + "te"]
        for name, v in features.items():
            out[k + name] = np.zeros((len(label), 11 + v.shape[1]))
        for start in range(0, len(train), 8):
            tr = train[start : start + 8]
            te = test[start : start + 8]
            state = np.stack([m.transform(b["state"], t)[1](b["state"]) for t in tr])
            for name, v in features.items():
                observed_value = v[actual] * observed[:, None]
                mat = 4 * np.c_[site, branch[label], observed_value]
                design = torch.cat([tensor(state), tensor(mat)[None].expand(len(tr), -1, -1)], 2)
                beta = gpu(design, tensor(b["win"])[None, :, None], tensor(tr[:, :, None])).cpu().numpy()
                if start == 0:
                    ref = m.logistic(np.c_[state[0], mat][tr[0]], b["win"][tr[0]], penalty=120)
                    np.testing.assert_allclose(beta[0], ref, atol=2e-6)
                for h, use in enumerate(te):
                    cut = state.shape[2] + site.shape[1]
                    out[k + name][use, 0] = np.c_[state[h, use], 4 * site[use]] @ beta[h, :cut]
                    out[k + name][use, 1:] = 4 * beta[h, cut:]
        print(split, torch.cuda.max_memory_allocated())
    np.savez(path("fit"), **out)


if __name__ == "__main__":
    main()
