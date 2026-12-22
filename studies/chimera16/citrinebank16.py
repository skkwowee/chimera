"""Citrine. Friendly side clocks and grouped refits for Beryl.

Reproduce Beryl's first-screen task and pre-pause features. Save
training targets separately by name. No unobserved opponent position
or identity in the friendly representation. Filter on available
history only. Development only. Two sides can share a kill.
"""

import numpy as np
from berylview16 import OUT, dataset, inputs, partners, sample

BANK = OUT / "citrinebank-local.npz"
SPLITS = ("strict", "teams", "maps")


def folds(d, r):
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, index, b = np.unique(demo, return_index=True, return_inverse=True)
    arena = d["map"].to_numpy()[r[index]]
    panel = dict(
        strict=list(partners(d, r[index], 0, "both", True)),
        teams=list(partners(d, r[index], 0, "both", False)),
        maps=[(arena != m, arena == m) for m in np.unique(arena)],
    )
    result = {}
    for s, pairs in panel.items():
        train, test = np.stack(pairs, axis=1)[:, :, b]
        assert not (train & test).any() and (test.sum(0) == 1).all()
        for a, k in zip(train, test, strict=True):
            assert not len(np.intersect1d(r[a], r[k]))
        result["train_" + s] = train
        result["test_" + s] = test
        print(s, len(pairs), train.sum(1).min(), flush=True)
    return result


def load():
    with np.load(BANK) as f:
        return dict(f)


def main():
    d, _, _, original = dataset()
    z = sample(d, original)
    forms = inputs(d, z)
    y = z.pop("targets")
    z.update({"target_" + k: v for k, v in y.items()})
    z.update({"form_" + k: v.astype("f") for k, v in forms.items()})
    z.update(folds(d, z["r"]))
    print(len(z["r"]), z["form_full"].shape, flush=True)
    assert len(z["r"]) == 13905 and (z["side"][z["g"]] == z["slot"] // 5).all()
    if BANK.exists():
        with np.load(BANK) as f:
            assert set(z) == set(f)
            for k, v in z.items():
                np.testing.assert_array_equal(v, f[k])
    else:
        np.savez(BANK, **z)


if __name__ == "__main__":
    main()
