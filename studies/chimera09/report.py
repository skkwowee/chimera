"""Compare fixed models and select checkpoint and head using only inner folds."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

root = Path("outputs/chimera09")
events = json.loads((root / "events.json").read_text())
rows = pd.read_csv(root / "rows.csv")
blocks = [[17, 41, 83], [109, 137, 173], [191, 223, 251], [269, 307, 347], [379, 401, 433]]
names = [f"{name}_{s}" for name in ("shared", "offset", "heads", "blend") for s in (240, 480, 960)]


def load(block, fold):
    raw = []
    check = None
    for kind in ["shared", "offset", "heads"]:
        scores = []
        for seed in blocks[block]:
            with np.load(root / f"b{block}_{fold}_{kind}_{seed}.npz") as z:
                ids = z["ids"]
                if scores or raw:
                    np.testing.assert_array_equal(ids, check)
                check = ids
                scores.append(z["p"])
        raw.append(np.mean(scores, axis=0))
    p = np.concatenate([q[:, 1] for q in raw] + [raw[2].mean(1)], axis=0).T
    assert np.isfinite(p).all()
    frame = rows.iloc[ids].copy()
    frame[names] = p
    return frame


def score(frame, cols):
    err = frame[cols].sub(frame.expanded, axis=0).pow(2)
    return err.groupby([frame.event, frame.series]).mean().groupby(level=0).mean()


def summarize(block):
    pair = {}
    for i in range(10):
        for j in range(i + 1, 10):
            sample = load(block, f"{i}-{j}")
            assert set(sample.event) == {events[i], events[j]}
            pair[i, j] = score(sample, names)
    results = []
    choices = {}
    for i, e in enumerate(events):
        inner = pd.DataFrame([pair[min(i, j), max(i, j)].loc[events[j]] for j in range(10) if i != j])
        best = inner.mean().idxmin()
        choices[e] = best
        hold = load(block, i)
        assert set(hold.event) == {e}
        hold["nested"] = hold[best]
        results.append(hold)
    pooled = pd.concat(results).sort_index()
    assert len(pooled) == 30158 and pooled.index.is_unique
    ext = load(block, "external")
    winner = score(pooled, names).mean().idxmin()
    choices["external"] = winner
    ext["nested"] = ext[winner]
    frame = pd.concat([pooled, ext])
    cols = names + ["nested"]
    frame.to_csv(root / f"predictions_{block}.csv.gz", index=False)
    (root / f"choices_{block}.json").write_text(json.dumps(choices, indent=2))
    scores = score(frame, cols)
    scores.to_csv(root / f"scores_{block}.csv")
    table = pd.DataFrame(
        {
            "archive": scores.loc[events].mean(),
            "mirage": score(pooled[pooled["map"] == "de_mirage"], cols).mean(),
            "others": score(pooled[pooled["map"] != "de_mirage"], cols).mean(),
            "late": score(pooled[pooled.seconds >= 12], cols).mean(),
            "Budapest": scores.loc["Budapest"],
            "StarSeries": scores.loc["StarSeries"],
        }
    )
    table.to_csv(root / f"summary_{block}.csv")
    return table


if __name__ == "__main__":
    tables = []
    for b in range(len(blocks)):
        if not (root / f"b{b}_8-9_heads_{blocks[b][-1]}.npz").exists():
            break
        tables.append(summarize(b))
    if tables:
        mean = sum(tables) / len(tables)
        mean.to_csv(root / "summary.csv")
        print("Completed independent seed blocks", len(tables))
        print(mean.round(6).to_string())
