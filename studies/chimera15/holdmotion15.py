"""Check holding the previous estimate when no active player has moved far."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from revision15 import windows
from revisionevents15 import strata
from revisionfilter15 import smooth
from swing15 import DEST, load_forecasts, weights


def main():
    from features14 import development

    d, _, m = load_forecasts()
    _, h, _, _ = development()
    n = len(d)
    prev, groups = windows(d, h)
    h = h[:n]
    clear = groups["stable"] & strata(h, np.load(DEST / "observed_local.npy", mmap_mode="r")[:n], groups)["none"]
    reduced = clear & ~groups["ten"]
    order = np.argsort(d.seconds.to_numpy())
    alive = h[:, -1, :, 5] > 0
    pos = h[:, 6:, :, :3].astype(float)
    net = (np.linalg.norm(pos[:, -1] - pos[:, 0], axis=-1) * alive).max(1)
    path = (np.linalg.norm(np.diff(pos, axis=1), axis=-1).sum(1) * alive).max(1)
    assert (net <= path + 1e-6).all()
    y = d.win.to_numpy()
    w = weights(d)
    forecasts = {"candidate": m["candidate"]["win"][:, 1], "control": m["control"]["win"][:, 1]}
    for key in ("steady", "steadymaps"):
        forecasts[key] = np.load(DEST / f"{key}-stable.npy").mean(0)
    rows = []
    masks = {f"net{limit}": reduced & (net < limit) for limit in (250, 300, 350, 400, 450, 500, 600)}
    masks.update(path400=reduced & (path < 400), ten=groups["quiet"] & (net < 400), all=clear & (net < 400))
    planted = h[:, -1, 0, 13] > 0
    masks.update(pre=masks["net400"] & ~planted, post=masks["net400"] & planted)
    assert masks["net400"].sum() == 528
    for model, p in forecasts.items():
        base = (p - y) ** 2
        for rule, mask in masks.items():
            assert (prev[mask] >= 0).all()
            direct = p.copy()
            direct[mask] = p[prev[mask]]
            for recipe, q in [("single", direct), ("recursive", smooth(p, prev, order, mask, 1.0))]:
                diff = base - (q - y) ** 2
                by = pd.Series(w * diff).groupby(d["map"].to_numpy()).sum()
                rows.append(
                    dict(
                        model=model,
                        rule=rule,
                        recipe=recipe,
                        windows=mask.sum(),
                        series=d[mask].series.nunique(),
                        maps=(by > 0).sum(),
                        reference=w @ base,
                        brier=w @ (base - diff),
                        **interval(d, w, diff),
                    )
                )
        # Random control matches counts by series, roster size, objective and 20-second clock bin.
        groups_ix = d.groupby([d.series, alive.sum(1), planted, d.seconds // 20]).indices
        random = np.random.default_rng(15)
        gain = w * (base - (p[prev.clip(min=0)] - y) ** 2)
        totals = np.zeros(2000)
        for ix in groups_ix.values():
            pool = ix[reduced[ix]]
            k = masks["net400"][pool].sum()
            if k:
                chosen = np.argpartition(random.random((len(totals), len(pool))), k - 1, axis=1)[:, :k]
                totals += gain[pool[chosen]].sum(1)
        actual = gain[masks["net400"]].sum()
        for row in rows:
            if row["model"] == model and row["rule"] == "net400" and row["recipe"] == "single":
                row["random_mean"] = totals.mean()
                row["random_exceed"] = (totals >= actual).mean()
    table = pd.DataFrame(rows)
    print(table[(table.model == "candidate") | (table.random_mean.notna())].round(7).to_string(index=False))
    for kind, block in [
        ("holdmotion", table.drop(columns=["random_mean", "random_exceed"])),
        ("holdrandom", table.dropna()),
    ]:
        block.to_csv(DEST / f"{kind}.csv", index=False)


if __name__ == "__main__":
    main()
