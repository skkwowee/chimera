"""Anorthite. First spectator calls for a specific first gun kill.

Select at most one call per list per round. A linked loss means
the initial gun killer dies by the two second horizon from any
cause. A same-tick second death can qualify. List eligibility uses
only current risk sets. No alerts are intended for live players.
"""

import numpy as np
import pandas as pd
from anorthitescore16 import OUT, J, data, labels, path, read
from axiniteprice16 import opposing
from tourmaliniteprice16 import common, joint, prices


def pairprob(p):
    """First gun kill indexed by victim, then within-side killer."""
    n = p.shape[1]
    first = p[:, :, :10, None]
    after = p[:, :, 11:111].reshape(len(p), n, 10, 10)[:, :, np.arange(10)[:, None], J]
    who = p[:, :, 352:].reshape(len(p), n, 10, 6)[..., :5]
    return dict(
        event=(first * who).mean(0), safe=(first * who * (1 - after)).mean(0), loss=(first * who * after).mean(0)
    )


def lists():
    z = data()
    y = labels(z)
    score = read(z, path("strict", "chain"))
    p = pairprob(score)
    q = pairprob(read(z, path("strict", "factor")))
    direct, rate = prices(z, "strict", common(z))
    z["direct"] = direct
    z["context"] = rate(joint(z, score)[0])
    z["risk"] = score[:, :, :10].mean(0)
    z["opener"] = np.zeros_like(z["risk"])
    z["opener"][:] = p["safe"].reshape(-1, 2, 5, 5)[:, ::-1].sum(2).reshape(-1, 10)

    def flip(a):
        return a.reshape(-1, 2, 5, 5)[:, ::-1].transpose(0, 1, 3, 2).reshape(-1, 10, 5)

    any_pair = flip(z["valid"])
    visible = z["edge"][..., 13] > 0
    blind = any_pair & ~visible & ~flip(visible)
    outside = flip(opposing(z))
    truth = y["event"][:, :60].reshape(-1, 10, 6)[:, :, :5].astype(bool)
    assert np.all(~truth | any_pair)
    for name, k, cut, m in [
        ("first", "event", 0.25, any_pair),
        ("survive", "safe", 0.2, any_pair),
        ("fall", "loss", 0.04, any_pair),
        ("outside", "event", 0.08, outside),
        ("obscured", "event", 0.1, blind),
    ]:
        values = np.where(m, p[k], -1).reshape(len(m), 50)
        best = values.argmax(1)
        prob = values.max(1)
        eligible = np.flatnonzero(prob >= cut)
        order = eligible[np.lexsort((eligible, -prob[eligible], z["tick"][eligible], z["r"][eligible]))]
        assert len(order)
        i = order[np.r_[True, np.diff(z["r"][order]) != 0]]
        v = best[i] // 5
        j = best[i] % 5
        actor = J[v, j]
        event = truth[i, v, j]
        dead = z["ten_y"][i, actor, 2].astype(bool)
        good = event & dict(event=np.ones(len(i), bool), safe=~dead, loss=dead)[k]
        lag = z["ten_death"][i, v]
        assert np.all((lag[good] > 0) & (lag[good] <= 128))
        yield z, name, cut, len(np.unique(z["r"][m.any((1, 2))])), i, v, actor, prob[i], q[k][i, v, j], good, event, lag


def main():
    rows = []
    for z, name, cut, n, i, _v, a, p, q, g, event, dt in lists():
        win = z["win"][i] == (z["side"][i] == a // 5)
        rows.append(
            dict(
                task=name,
                threshold=cut,
                eligible=n,
                calls=len(i),
                coverage=len(i) / n,
                hits=g.sum(),
                misses=(~g).sum(),
                right_pair=event.sum(),
                pred=p.mean(),
                factor=q.mean(),
                observed=g.mean(),
                median=np.median(dt[g]) / 64,
                half=(dt[g] >= 32).sum(),
                second=(dt[g] >= 64).sum(),
                won=win[g].sum(),
                total_wins=win.sum(),
                fires=z["32_ten_events"][i, a, 0].any(1).sum(),
            )
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "anorthitecalls.csv", index=False, float_format="%.9f")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
