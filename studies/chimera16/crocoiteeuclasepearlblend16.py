"""Transfer only relative second-event information, preserving the first kill law."""

import numpy as np
from crocoiteeuclasepearlpair16 import SPLITS, aggregate, old, path


def normalize(x, total):
    return x * (total / x.sum(1, keepdims=True).clip(1e-35))


def variants(base, bank):
    first = base.sum(1, keepdims=True)
    multi = base[:, 1:].sum(1, keepdims=True)
    yield "reference", base
    for name in ("project", "now", "wrong", "reverse", "prior", "timed", "cue", "peer", "old"):
        v = bank[name]
        source = bank["project"] if name in ("cue", "peer", "old", "timed") else bank["move"]
        delta = np.log(v.clip(1e-30)) - np.log(source.clip(1e-30))
        gain = delta.clip(-1.5, 1.5)
        yield name, normalize(base * np.exp(gain), first)
        if name in ("project", "cue", "wrong"):
            yield name + "_half", normalize(base * np.exp(0.5 * gain), first)
            yield name + "_inverse", normalize(base * np.exp(-0.5 * gain), first)
        # Hold whether a second kill happens fixed for each first killer.
        mix = normalize((base[:, 1:] * v[:, 1:]).clip(0) ** 0.5, multi)
        yield name + "_mix", np.c_[base[:, 0], mix]
        p = normalize(base[:, 1:] * np.exp(gain[:, 1:]), multi)
        yield name + "_only", np.c_[base[:, 0], p]


def main():
    out = {}
    with (
        np.load(path("data")) as a,
        np.load(path("pair")) as h,
        np.load(path("link")) as f,
        np.load(old("hybrid")) as check,
    ):
        for split in SPLITS:
            k = split + "_"
            ref = check[k + "adjust_order"][:, -1]
            bank = {j[len(k) :]: f[j].astype(float) for j in f if j.startswith(k)}
            base = h[split]
            for name, x in variants(base, bank):
                np.testing.assert_allclose(x.sum(1), base.sum(1), atol=1e-9)
                pred = aggregate(a, x, ref[:, 0])
                if name == "reference":
                    np.testing.assert_allclose(pred, ref, atol=1e-8)
                if name.endswith(("_mix", "_only")):
                    np.testing.assert_allclose(pred[:, :3], ref[:, :3], atol=1e-8)
                np.testing.assert_allclose(pred.sum(1), 1, atol=1e-8)
                out[k + name] = pred
            print(split)
    np.savez(path("blend"), **out)


if __name__ == "__main__":
    main()
