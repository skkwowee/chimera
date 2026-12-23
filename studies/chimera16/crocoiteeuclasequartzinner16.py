"""Summarize nested and outer trajectory laws using exactly the same map."""

import numpy as np
from crocoiteeuclasepearlbank16 import FILE as OUTER
from crocoiteeuclasepearlbank16 import compile_process, ordered
from crocoiteeuclasepearlflow16 import COUNT
from crocoiteeuclasequartznest16 import FILE as NEST
from crocoiteeuclasequartznest16 import OUT, SPLITS, graph, load

FILE = OUT / "crocoiteeuclasequartzinner-local.npz"


def compact(x, p):
    # For every event class retain probability, expected signed losses,
    # expected total casualties and squared signed losses.
    d = COUNT[:, 1] - COUNT[:, 0]
    basis = np.c_[np.ones(36), d, COUNT.sum(1), d * d]
    m = x[:, :, :36] @ basis
    np.testing.assert_allclose(m[:, :, 0].sum(1), 1, atol=1e-8)
    return np.c_[m.reshape(len(m), 24), p]


def main():
    b, z, d, _ = load()
    call = compile_process()
    roster = np.ascontiguousarray(b["alive"] @ (1 << np.arange(10)), dtype=np.int32)
    parts = graph(b)[-3:]
    series = d.series.to_numpy()[z["r"][b["s"]]]
    out = {}
    with np.load(NEST) as records, np.load(OUTER) as f:
        a = dict(records)
        group = a["group"]
        for split in SPLITS:
            tr = b[split + "_tr"]
            te = b[split + "_te"]
            assert not (tr & te).any()
            result = np.zeros((*tr.shape, 28), dtype="f")
            for h in range(3):
                assert not np.intersect1d(series[group == h], series[group != h]).size
                k = split + str(h)
                rows, cols = np.where(tr & (group == h))
                v = a[k]
                seq = a[k + "_seq"]
                assert len(v) == len(seq) == len(cols)
                for j in np.array_split(np.arange(len(cols)), 1 + len(cols) // 5000):
                    r = roster[cols[j]]
                    x = np.zeros((len(j), 6, 46))
                    rate = np.ascontiguousarray(v[j].transpose(0, 3, 1, 2), dtype=float)
                    status = call(len(j), 4, rate, r, x)
                    if status:
                        raise ValueError(status)
                    result[rows[j], cols[j]] = compact(x, ordered(seq[j], parts))
                print(k, len(cols), flush=True)
            assert not result[~tr].any()
            np.testing.assert_allclose(result[tr, :24:4].sum(1), 1, atol=1e-6)
            out[split] = result
            k = split + "_step"
            out[split + "_outer"] = compact(f[k], f[k + "_order"])
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
