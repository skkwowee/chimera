"""Integrate the identity and timing of a hypothetical first kill over all legal replies."""

import numpy as np
from crocoiteeuclasefoamanswer16 import ALLOW, MODES, ROLE, SPLITS, G, V, clock, data, ember, inputs, load, store


def variants(name):
    yield name, "response"
    if name in ("clock", "helper"):
        yield name + "Flat", "flat"
        yield name + "Action", "action"
        yield name + "Reverse", "reverse"


def main():
    b, _, _, _ = load()
    f = data()
    with np.load(ember("roll")) as ref:
        first = {s: ref[s + "_response_first"] for s in SPLITS}
    with np.load(store("answer")) as a:
        weights = dict(a)
    with np.load(store("time")) as a:
        timing = dict(a)
    fold = {s: b[s + "_te"].argmax(0) for s in SPLITS}
    out = {}
    q, p = np.where(f["mask"])
    n = len(b["s"])
    for name in MODES:
        for split in SPLITS:
            for tag, _ in variants(name):
                key = split + "_" + tag
                out[key + "_second"] = np.zeros((n, 50))
                out[key + "_reply"] = np.zeros((n, 10))
                law = np.zeros((n, 11))
                law[:, 0] = 1 - first[split].sum(1)
                out[key + "_law"] = law
        for start in range(0, len(q), 2048):
            r, j = q[start : start + 2048], p[start : start + 2048]
            x = inputs(f, r, j, name)
            side = V[j] // 5
            mask = f["mask"][r] & ALLOW[j]
            role = ROLE[j]
            for split in SPLITS:
                w = weights[split + "_" + name][fold[split][r]]
                intensity = np.exp(np.einsum("ijk,ik->ij", x, w[:, : x.shape[2]])) * mask
                totals = np.einsum("ij,ijk->ik", intensity, role)
                if name == "constant":
                    scale = np.ones((len(r), 6, 4))
                else:
                    offset = w[:, -6:-3] @ clock(np.arange(6)).T
                    scale = np.exp(
                        offset[:, :, None]
                        + clock(np.arange(6))[None, :, :1] * np.c_[w[:, -3:], np.zeros(len(w))][:, None, :]
                    )
                denom = 1 + np.einsum("ijk,ik->ij", scale, totals)
                mass = first[split][r, j, None]
                for tag, t in variants(name):
                    key = split + "_" + tag
                    tau = timing[split + "_" + ("response" if t == "reverse" else t)][r, j]
                    if t == "reverse":
                        tau = tau[:, ::-1]
                    a = mass * tau / denom
                    factors = np.einsum("ij,ijk->ik", a, scale)
                    follow = intensity * np.einsum("ijk,ik->ij", role, factors)
                    law = out[key + "_law"]
                    np.add.at(law, (r, 1 + side), a.sum(1))
                    for h in range(4):
                        np.add.at(law, (r, 3 + 4 * side + h), totals[:, h] * factors[:, h])
                    np.add.at(out[key + "_second"], r, follow)
                    np.add.at(out[key + "_reply"], r, (follow * role[:, :, 0]) @ np.eye(10)[G])
        for split in SPLITS:
            for tag, _ in variants(name):
                key = split + "_" + tag
                law = out[key + "_law"]
                np.testing.assert_allclose(law.sum(1), 1, atol=1e-8)
                np.testing.assert_allclose(law[:, 3:].sum(1), out[key + "_second"].sum(1), atol=1e-9)
                np.testing.assert_allclose(law[:, [3, 7]].sum(1), out[key + "_reply"].sum(1), atol=1e-9)
        print(name)
    np.savez(store("roll"), **out)


if __name__ == "__main__":
    main()
