"""Do other players predict competing openings on frozen pre-contact clocks?"""

import numpy as np
import pandas as pd
from worldrelayhazard16 import OUT, forecast, observations


def context(bank, x, i, j, line, proj, angle, fire):
    slots = np.arange(10)
    team = slots // 5
    opp = team[:, None] != team[None, :]
    in_pair = (slots == i[:, None]) | (slots == j[:, None])
    shared = opp & (in_pair[:, :, None] ^ in_pair[:, None, :])
    remote = opp & ~in_pair[:, :, None] & ~in_pair[:, None, :]
    assert (shared.sum((1, 2)) == 16).all() and (remote.sum((1, 2)) == 32).all()
    near = np.exp(-np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3) / 600)
    aim = np.exp(-angle / 16)
    main = bank["forward"]

    def pool(mask, focus, offset):
        def peak(v):
            return (mask * v).max((1, 2))

        future = proj[:, offset : offset + 2].max(1)
        return np.c_[peak(near), peak(focus), peak(line), peak(line * focus), peak(future), peak(future * focus)]

    def split(focus, offset):
        return np.c_[main, pool(shared, focus, offset), pool(remote, focus, offset)]

    peer = 5 * team + (slots + 1) % 5
    full = split(aim, 0)
    return dict(
        pair=main,
        pooled=np.c_[main, pool(shared | remote, aim, 0)],
        split=full,
        reverse=split(aim, 2),
        wrong=split(aim[:, peer, :], 0),
        sounds=np.c_[full, (fire * (~in_pair)[:, :, None]).sum(1) / 8],
    )


def run():
    d, bank, lag, pair, _ = observations(range_grid=True, field=context)
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.pair.str.split("|", regex=False)
    _, index, count = np.unique(d.key, return_inverse=True, return_counts=True)
    weights = 1 / count[index]
    short = pair & (lag >= 16) & (lag <= 64)
    delayed = pair & (lag > 64) & (lag <= 192)
    targets = [short, delayed, short | delayed, ~pair & (lag <= 192), lag > 192]
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", d.pair.to_numpy())]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        preds = {name: forecast(x, s, weights, lag, pair, masks, targets) for name, x in bank.items()}
        for j, (task, y) in enumerate(zip(["short", "delayed", "wide", "other", "quiet"], targets, strict=True)):
            for m, model in enumerate(["direct", "hazard"]):
                for name, ref in [
                    ("pair", "pair"),
                    ("pooled", "pair"),
                    ("split", "pair"),
                    ("split", "pooled"),
                    ("reverse", "split"),
                    ("wrong", "split"),
                    ("sounds", "split"),
                    ("sounds", "pair"),
                ]:
                    p = preds[name][m, j]
                    loss = (p - y) ** 2
                    delta = loss - (preds[ref][m, j] - y) ** 2
                    lo, hi = np.quantile(boot(weights * delta) / boot(weights), [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            model=model,
                            task=task,
                            features=name,
                            ref=ref,
                            brier=np.average(loss, weights=weights),
                            delta=np.average(delta, weights=weights),
                            low=lo,
                            high=hi,
                        )
                    )
    df = pd.DataFrame(rows)
    old = pd.read_csv(OUT / "worldrelayhazard16_scores.csv")
    keys = ["split", "task", "model"]
    np.testing.assert_allclose(
        df[df.features == "pair"].sort_values(keys).brier,
        old[old.policy != "false5"].sort_values(keys).brier,
        atol=1e-7,
    )
    print(df[(df.features == "split") & (df.ref == "pair")].to_string(index=False))
    df.to_csv(OUT / "worldrelayfield16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
