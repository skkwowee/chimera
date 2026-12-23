"""Value a candidate first kill by live counts, relative kit and available cover at the decision."""

import numpy as np
from crocoiteeuclaselarchprice16 import prices
from crocoiteeuclaseumberprice16 import matched, spread
from crocoiteeuclasexylemdata16 import G, V, rotate
from crocoiteeuclaseyarrownet16 import SPLITS, load, path, prev, store


def cases(b, z, f):
    live = b["alive"]
    count = live.reshape(-1, 2, 5).sum(2)
    x = z["x"][b["s"], np.searchsorted(z["off"], 32)]
    kit = x[:, :, [5, 6, 7]] / np.array([100, 100, 4500])
    avg = (kit * live[:, :, None]).reshape(-1, 2, 5, 3).sum(2) / count[:, :, None]
    rel = kit - np.repeat(avg, 5, axis=1)
    back = b["killer"][:, None] == V
    sign = np.where(V < 5, -1.0, 1.0)
    first = np.dstack([np.ones_like(back), np.broadcast_to(sign, back.shape), back, back * sign])
    own = count[:, V // 5]
    other = count[:, G // 5]
    num = np.dstack([first, (own == 1) * sign, (own == 2) * sign, (other == 1) * sign, (other - own) * sign / 4])

    def roles(k):
        return np.dstack([k[:, V], k[:, G]]) * sign[None, :, None]

    row = np.arange(len(live))[:, None]
    cover = f["32_leadhelp"][:, :, :3] * sign[None, :, None]
    return dict(
        simple=first,
        count=num,
        kit=np.dstack([num, roles(rel)]),
        wrong=np.dstack([num, roles(rel[row, rotate(live)])]),
        support=np.dstack([num, cover]),
        full=np.dstack([num, roles(rel), cover]),
    )


def main():
    b, z, _, _ = load()
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(prev("data")) as f:
        obs = f["y"]
        models = cases(b, z, f)
    out = {}
    for tag, x in models.items():
        hit = (obs[:, :, None] * x).sum(1)
        options = np.concatenate([x, np.zeros_like(x[:, :1])], axis=1)
        for split in SPLITS:
            tmp, _ = matched(b, a, split, 32)
            out[split + "_" + tag] = prices(tmp, split, site, hit, options)
        print(tag)
    np.savez(store("value"), **out)


if __name__ == "__main__":
    main()
