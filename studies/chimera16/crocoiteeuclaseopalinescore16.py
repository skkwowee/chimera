"""Ten-player risk, first two kills and propagation into the count price."""

import numpy as np
import pandas as pd
from crocoiteeuclaseindigolinks16 import labels
from crocoiteeuclasemistnet16 import DATA
from crocoiteeuclasemisttilt16 import PRICE, expit, shift, terms
from crocoiteeuclasenovatail16 import FILE as TAIL
from crocoiteeuclasenovatail16 import canonical, load, losses, score, units
from crocoiteeuclaseopalinelaw16 import COMMON, OUT, SPLITS, path
from crocoiteeuclasezincitefinal16 import FILE as PRIOR


def evaluate(modes=COMMON, stem="score", refs=("base", "up")):
    b, z, d, _ = load()
    trade, streak, times, _, tie = labels(b, z)
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    t = z["t"][b["s"]]
    clean = canonical(r, t)
    y = b["y"].any(2).astype(float)
    size = b["alive"].reshape(-1, 2, 5).sum(2)
    grid = np.indices((6, 6)).reshape(2, -1).T
    net = grid[:, 1] - grid[:, 0]
    count = y.reshape(-1, 2, 5).sum(2).astype(int) @ np.array([6, 1])
    c = terms(size[:, None], np.minimum(grid[None], size[:, None]), b["state"][:, 0, None], "count")
    reply = b["lag"][np.arange(len(y)), b["killer"], None]
    assert (reply > 0).all()
    with np.load(DATA) as a:
        q = a["q"]
        aim = np.bincount(q, weights=a["view"][:, 0] >= 0.25) > 0
    plan = units(dict(r=ids), r, dict(all=r >= 0, canonical=clean, aimed=aim, quiet=~aim))
    seq = units(dict(r=ids), r, dict(untied=~tie))
    rows = []
    iq, ip = np.where(b["alive"])
    people = units(dict(r=ids), r[iq], dict(players=iq >= 0))
    with np.load(TAIL) as tail, np.load(PRICE) as price, np.load(PRIOR) as prior:
        for split in SPLITS:
            k = split + "_"
            anchor = tail[k + "cap"]
            x = price[k + "spread_count"]
            table = expit(x[:, :1] + np.einsum("ijk,ik->ij", c, x[:, 1:]))
            costs = {}
            players = {}
            order = {}
            for mode in modes:
                with np.load(path("law" + mode)) as f:
                    raw, p, pmf, time, v = [f[k + j] for j in ("raw", "matched", "pmf", "time", "trade")]
                if mode == "base":
                    np.testing.assert_allclose(raw, prior[k + "instant"][:, :10], atol=2e-6)
                    ref = (table * pmf).sum(1)
                win = shift(anchor, (table * pmf).sum(1), ref, 1)
                players[mode] = losses(y[iq, ip], raw[iq, ip])
                individual = ((raw - y) ** 2).sum(1) / size.sum(1)
                log = -np.log(np.where(y > 0, raw, 1 - raw).clip(1e-12)).sum(1) / size.sum(1)
                costs[mode] = np.c_[
                    individual,
                    log,
                    ((raw - y) ** 2).sum(1),
                    ((p - y) ** 2).sum(1),
                    -np.log(np.where(y > 0, p, 1 - p).clip(1e-12)).sum(1),
                    ((pmf - np.eye(36)[count]) ** 2).sum(1),
                    (pmf @ net - net[count]) ** 2,
                    ((time - (reply <= np.arange(32, 129, 32))) ** 2).mean(1),
                    losses(b["win"], win),
                ]
                order[mode] = np.c_[
                    (v[:, -1, 0] - trade) ** 2, (v[:, -1, 1] - streak) ** 2, (v[:, -1, 3] - (times[:, 1] <= 128)) ** 2
                ]
            for key in refs:
                score(
                    rows,
                    d,
                    plan if key == "base" else {"all": plan["all"]},
                    split,
                    stem,
                    costs,
                    ["death", "nll", "raw", "matched", "player_log", "counts", "margin", "killer", "win", "log"],
                    key,
                )
                score(rows, d, people, split, stem, players, ["brier", "log"], key)
                score(rows, d, seq, split, stem, order, ["trade", "streak", "multiple"], key)
            print(split)
    pd.DataFrame(rows).to_csv(OUT / ("crocoiteeuclaseopaline" + stem + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    evaluate()
