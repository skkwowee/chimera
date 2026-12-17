"""Check whether reduced-tie shrinkage survives different visit selection rules."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from reliability16 import score

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    live = (h[: len(dev), -1, :, 5] > 0).reshape(-1, 2, 5).sum(2)
    planted = h[: len(dev), -1, 0, 13] > 0
    equal = live[:, 0] == live[:, 1]
    full = live.sum(1) == 10
    phases = dict(reduced=equal & ~full & ~planted, ten=full & ~planted, uneven=~equal & ~planted, planted=planted)
    assert (np.stack(list(phases.values())).sum(0) == 1).all()
    keys = ["series", "demo", "round"]
    out = []
    for split in ("teams", "maps"):
        p = np.load(OUT / f"bridge-{split}-local.npz")["base"]
        for phase, mask in phases.items():
            sample = dev[mask].sort_values("seconds")
            first = sample.drop_duplicates(keys)
            for selection, frame in dict(
                round=sample,
                visit=sample,
                first=first,
                early=sample[sample.seconds <= 45].drop_duplicates(keys),
                late=sample[sample.seconds > 45].drop_duplicates(keys),
            ).items():
                if frame.series.nunique() != 16:
                    continue
                w = weights(frame) if selection != "visit" else np.full(len(frame), 1 / len(frame))
                ix = frame.index.to_numpy()
                y = frame.win.to_numpy()
                base = p[ix]
                new = 0.5 * base + 0.25
                original = score(base, y, w)
                adjusted = score(new, y, w)
                delta = (base - y) ** 2 - (new - y) ** 2
                np.testing.assert_allclose(w @ delta, original["brier"] - adjusted["brier"], atol=1e-10)
                values = (
                    pd.DataFrame(dict(series=frame.series.to_numpy(), gain=delta * w, mass=w)).groupby("series").sum()
                )
                loo = (w @ delta - values.gain) / (1 - values.mass)
                out.append(
                    dict(
                        split=split,
                        phase=phase,
                        selection=selection,
                        windows=len(ix),
                        reference=original["brier"],
                        brier=adjusted["brier"],
                        before_ece=original["ece"],
                        after_ece=adjusted["ece"],
                        loo_min=loo.min(),
                        loo_max=loo.max(),
                        **interval(frame, w, delta),
                    )
                )
    result = pd.DataFrame(out)
    assert np.isfinite(result.select_dtypes("number")).all().all()
    prev = pd.read_csv(OUT / "ties.csv")
    for row in result[(result.phase == "reduced") & result.selection.isin(["round", "first"])].itertuples():
        tag = "tiedfirst" if row.selection == "first" else "tied"
        before = prev[(prev.split == row.split) & (prev["sample"] == tag) & (prev.recipe == "shrink")]
        np.testing.assert_allclose(before.gain.item(), row.gain, atol=1e-9)
    print(result[(result.phase == "reduced") | (result.selection == "first")].round(5).to_string(index=False))
    result.to_csv(OUT / "shrink.csv", index=False)


if __name__ == "__main__":
    main()
