"""Check action indexing by explicit enumeration and verify inner separation."""

import numpy as np
from crocoiteeuclasenacrecal16 import NET, SPLITS, labels, load
from crocoiteeuclasenacrechain16 import graph


def main():
    b, z, d, _ = load()
    f, s, target, tie, normal, reply, again = graph(b)
    trade, streak, times, plan, skip = labels(b, z)
    np.testing.assert_array_equal(target, trade)
    np.testing.assert_array_equal(skip, tie)
    live = b["mask"].reshape(len(tie), 50)
    assert not f[~live].any() and not s[~live].any()
    assert not (reply & again).any()
    assert not (normal & (reply | again)).any()

    def link(k):
        u = k // 5
        return u, (1 - u // 5) * 5 + k % 5

    for k in range(50):
        victim, shooter = link(k)
        for j in range(50):
            dead, source = link(j)
            ok = victim not in (dead, source)
            assert bool(normal[k, j] | reply[k, j] | again[k, j]) == ok
            assert bool(reply[k, j]) == (ok and dead == shooter)
            assert bool(again[k, j]) == (ok and source == shooter)
            assert bool(reply[k, j]) == (dead == shooter and source % 5 != victim % 5)
    assert np.array_equal(streak, s.any(1) & again[f.argmax(1), s.argmax(1)])
    series = d.series.to_numpy()[z["r"][b["s"]]]
    with np.load(NET) as a:
        group = a["group"]
        for split in SPLITS:
            bank = a[split]
            assert not bank[~b[split + "_tr"]].any()
            for tr, te in zip(b[split + "_tr"], b[split + "_te"], strict=True):
                assert not (tr & te).any()
                for h in range(3):
                    assert not np.intersect1d(series[tr & (group == h)], series[tr & (group != h)]).size
    print("2500 action pairs, all inner groups and training masks checked")


if __name__ == "__main__":
    main()
