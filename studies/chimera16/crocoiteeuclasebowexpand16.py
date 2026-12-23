"""Expand the conditional model for each eligible pair, checking against the earlier-only Arc model."""

import numpy as np
from crocoiteeuclasebowlaw16 import LOOK, SPLITS, C, arc, curves, intervals, load, path, prior, store, timeline, zen
from crocoiteeuclasebowrelay16 import ALLOW, ROLE, TAGS, TIME, V, base, extra, links


def main():
    b, z, _, _ = load()
    data = links(b, z)
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(prior("data")) as f:
        pair = dict(f)
    with np.load(arc("data")) as f:
        bank = dict(f)
    out = {}
    masses = {}
    row, col = np.where(pair["mask"])
    with (
        np.load(prior("net")) as net,
        np.load(zen("precision")) as old,
        np.load(arc("gap")) as gap,
        np.load(store("relay")) as params,
        np.load(store("law")) as ref,
    ):
        for split in SPLITS:
            combined = {**dict(old), split + "_forward_64": gap[split + "_context_64"]}
            stages = dict(curves(timeline(net, split, a), combined, split))["forward"]
            masses[split] = intervals(stages)[row, col]
            assert (b[split + "_te"].sum(0) == 1).all()
        for tag in TAGS:
            x = base(pair, bank, tag)
            d = x.shape[2]
            weights = {}
            for split in SPLITS:
                k = split + "_" + tag
                weights[split] = params[k][b[split + "_te"].argmax(0)]
                out[k] = np.zeros((len(x), len(C)))
                out[k][:, 0] = ref[split + "_cue"][:, 0]
                out[k + "_second"] = np.zeros((len(x), 50))
            for start in range(0, len(row), 4096):
                idx = slice(start, start + 4096)
                i, j = row[idx], col[idx]
                extra_x = extra(pair, data, i, j, tag)
                u, v = np.where(ALLOW[j] & pair["mask"][i])
                h = j[u]
                label = 3 + 4 * (V[h] // 5) + ROLE[h, v].argmax(1)
                branch = LOOK[label, V[h], V[v]]
                assert (branch >= 0).all()
                for split in SPLITS:
                    k = split + "_" + tag
                    w = weights[split][i]
                    logits = np.einsum("ijk,ik->ij", x[i], w[:, :d]) + np.einsum(
                        "ijk,ik->ij", ROLE[j, :, :3], w[:, -5:-2]
                    )
                    if extra_x.shape[2]:
                        logits += np.einsum("ijk,ik->ij", extra_x, w[:, d:-5])
                    raw = np.exp(logits) * ALLOW[j] * pair["mask"][i]
                    factor = np.exp(w[:, -2:] @ TIME.T)
                    scale = masses[split][idx] / (1 + raw.sum(1, keepdims=True) * factor)
                    single = scale.sum(1)
                    p = raw * (scale * factor).sum(1, keepdims=True)
                    np.add.at(out[k], (i, LOOK[1 + V[j] // 5, V[j], 10]), single)
                    np.add.at(out[k], (i[u], branch), p[u, v])
                    np.add.at(out[k + "_second"], (i[u], v), p[u, v])
            for split in SPLITS:
                k = split + "_" + tag
                np.testing.assert_allclose(out[k].sum(1), 1, atol=1e-10)
                np.testing.assert_allclose(out[k + "_second"].sum(1), out[k][:, C >= 3].sum(1), atol=1e-10)
                if tag == "early":
                    for name in ("", "_second"):
                        np.testing.assert_allclose(out[k + name], ref[split + "_stale" + name], atol=1e-8)
            print(tag)
    np.savez(store("expand"), **out)


if __name__ == "__main__":
    main()
