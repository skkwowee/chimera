"""Compare equivalent allocations of an unchanged prediction and audit frozen player terms."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts, windows
from reliability16 import score
from scipy.special import expit

# isort: split
from firstweight15 import interval
from swing15 import weights


def stability(frame, active, parts, split, sample):
    ix = frame.index.to_numpy()
    live = active[ix].reshape(-1, 2, 5)
    n = live.sum(-1)
    eligible = n >= 3
    keep = eligible.any(1)
    use = frame[keep]
    w = weights(use) if sample != "quiet" else np.full(len(use), 1 / len(use))

    def reduce(v):
        return (v * eligible).sum(1)[keep] / eligible.sum(1)[keep]

    def winner(t):
        x = np.abs(t.reshape(-1, 2, 5))
        assert np.all(x[~live] == 0)
        top = (x == x.max(2, keepdims=True)) & live
        return top / top.sum(2, keepdims=True).clip(min=1)

    raw = parts[:, ix, 1:11]
    centered = parts[:, ix, 11:21]
    rows = []
    for comparison, a, b in [
        ("raw_seeds", raw[:3].mean(0), raw[3:].mean(0)),
        ("centered_seeds", centered[:3].mean(0), centered[3:].mean(0)),
        ("equivalent", raw.mean(0), centered.mean(0)),
    ]:
        top = winner(a)
        other = winner(b)
        agree = reduce((top * other).sum(2))
        chance = reduce(1 / n.clip(min=1))
        signed = reduce(((np.sign(a * b) > 0).reshape(-1, 2, 5) * live).sum(2) / n.clip(min=1))
        rows.append(
            dict(
                split=split,
                sample=sample,
                comparison=comparison,
                windows=len(use),
                team_visits=int(eligible.sum()),
                agreement=w @ agree,
                chance=w @ chance,
                sign_match=w @ signed,
                **interval(use, w, agree - chance),
            )
        )
    return rows


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    _, g = windows(dev, h)
    live = h[: len(dev), -1, :, 5] > 0
    quiet = dev[g["quiet"]]
    first = quiet.sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    rows = []
    rankings = []
    for split in ["teams", "maps"]:
        z = np.load(OUT / f"terms-{split}.npz")
        parts = z["parts"].astype(float)
        assert parts.shape == (6, len(dev), 21)
        np.testing.assert_allclose(z["winner"][:3], np.load(OUT / f"additive-{split}-person.npy"), atol=1e-5)
        for start in (1, 11):
            reconstructed = expit(parts[:, :, 0] + parts[:, :, start : start + 10].sum(-1))
            np.testing.assert_allclose(z["winner"], reconstructed, atol=1e-6)
        base = np.load(OUT / f"bridge-{split}-local.npz")["base"]
        p = dict(base=base)
        pairs = []
        for bank, ids in [("original", slice(0, 3)), ("fresh", slice(3, None)), ("pooled", slice(None))]:
            full = bank + "_full"
            p[full] = z["winner"][ids].mean(0)
            p[bank + "_zero"] = expit(parts[ids, :, 0]).mean(0)
            pairs.append((bank + "_zero", full))
            for i, key in enumerate(["forward", "reverse", "one", "two"]):
                p[bank + "_" + key] = z["probe"][i, ids].mean(0)
                pairs.append((bank + "_" + key, full))
            extra = bank + "_adjusted"
            p[extra] = np.clip(base + p[full] - p[bank + "_zero"], 0, 1)
            pairs.append(("base", extra))
        np.savez(OUT / f"terms-{split}-local.npz", **p)
        for sample, frame in dict(
            all=dev, quiet=quiet, first=first, stable=dev[g["stable"]], changed=dev[g["changed"]]
        ).items():
            ix = dev.index.get_indexer(frame.index)
            np.testing.assert_array_equal(ix, frame.index)
            rankings.extend(stability(frame, live, parts, split, sample))
            w = weights(frame) if sample != "quiet" else np.full(len(frame), 1 / len(frame))
            y = frame.win.to_numpy()
            for a, b in pairs:
                old = (p[a][ix] - y) ** 2
                new = (p[b][ix] - y) ** 2
                stats = score(p[b][ix], y, w)
                rows.append(
                    dict(
                        split=split,
                        sample=sample,
                        windows=len(ix),
                        control=a,
                        recipe=b,
                        reference=w @ old,
                        brier=w @ new,
                        ece=stats["ece"],
                        auc=stats["auc"],
                        **interval(frame, w, old - new),
                    )
                )
    table = pd.DataFrame(rows)
    rank = pd.DataFrame(rankings)
    for data, count, name in [(table, 180, "terms"), (rank, 30, "rank")]:
        assert len(data) == count and np.isfinite(data.select_dtypes("number")).all().all()
        data.to_csv(OUT / f"{name}.csv", index=False)
        print(data[data["sample"] == "all"].round(6).to_string(index=False))
    np.testing.assert_allclose(rank.agreement - rank.chance, rank.gain, atol=1e-9)
    np.testing.assert_allclose(table.reference - table.brier, table.gain, atol=1e-9)


if __name__ == "__main__":
    main()
