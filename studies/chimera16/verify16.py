"""Cross-check aggregate win scores directly from per-seed and per-window local forecasts."""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts, windows


def main():
    from checksocial16 import verify_behavior

    verify_behavior()
    dev, _, m = load_forecasts()
    _, h, _, _ = development()
    prev, g = windows(dev, h)
    first = dev[g["quiet"]].sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    groups = {"first": first, "all": dev, **{k: dev[g[k]] for k in ["stable", "quiet", "changed", "other"]}}
    active = (h[: len(dev), :, :, 5] > 0).reshape(len(dev), 17, 2, 5).sum(3)
    present = np.load(OUT / "inventory-local.npy", mmap_mode="r")[: len(dev), -1, :, 0].any(1)
    groups["postplant"] = dev[h[: len(dev), -1, 0, 13] > 0]
    groups["carrying"] = dev[present & (active[:, -1, 0] >= 2) & (h[: len(dev), -1, 0, 13] == 0)]
    same = active[:, :, 0] == active[:, :, 1]
    mask = same[:, -1] & (active[:, -1, 0] < 5) & (h[: len(dev), -1, 0, 13] == 0)
    groups.update(
        tied=dev[mask],
        tiedfirst=dev[mask].sort_values("seconds").drop_duplicates(["series", "demo", "round"]),
        tiedrecent=dev[mask & ~same.all(1)],
        tiedsteady=dev[mask & same.all(1)],
    )
    for study, count in [
        ("history", 63),
        ("surprise", 28),
        ("blind", 63),
        ("short", 63),
        ("innovation", 44),
        ("value", 123),
        ("mask", 50),
        ("social", 73),
        ("exchange", 73),
        ("bridge", 100),
        ("audit", 180),
        ("timing", 73),
        ("retrieve", 90),
        ("additive", 73),
        ("terms", 180),
        ("relative", 73),
        ("anchor", 73),
        ("habit", 73),
        ("support", 73),
        ("continuation", 73),
        ("neighbors", 73),
        ("kinetic", 73),
        ("response", 73),
        ("relay", 73),
        ("onset", 73),
        ("attend", 73),
        ("dyad", 73),
        ("wave", 73),
        ("collective", 73),
        ("rebuild", 72),
        ("adapter", 66),
        ("anticipate", 66),
        ("conditional", 66),
        ("edge", 66),
        ("spatial", 66),
        ("flow", 66),
        ("chronology", 66),
        ("recent", 66),
        ("leader", 66),
        ("contest", 66),
        ("centered", 66),
        ("severity", 66),
        ("marginal", 66),
        ("scenario", 66),
        ("race", 66),
        ("ending", 66),
        ("timed", 66),
        ("full", 66),
        ("trade", 66),
        ("credit", 66),
        ("second", 66),
        ("shared", 66),
        ("equipment", 112),
        ("kitvalue", 66),
        ("ring", 66),
        ("draft", 66),
        ("exposure", 66),
        ("focus", 66),
        ("readywin", 66),
        ("cueaim", 66),
        ("spotaim", 66),
        ("converge", 88),
        ("withdraw", 88),
        ("exact", 66),
        ("resolve", 66),
        ("chain", 66),
        ("relief", 66),
        ("amplify", 36),
        ("ablate", 54),
        ("transfer", 42),
        ("scale", 54),
        ("habitcheck", 270),
        ("content", 120),
        ("combine", 70),
        ("smooth", 24),
        ("risk", 60),
        ("difference", 73),
        ("contrast", 80),
        ("ties", 122),
        ("concept", 73),
    ]:
        report = pd.read_csv(OUT / f"{study}.csv")
        assert len(report) == count and not report.duplicated(["sample", "split", "control", "recipe"]).any()
        for split in ["teams", "maps"]:
            suffix = "maps" if split == "maps" else ""
            p = {
                "incumbent": m["candidate"]["win"][:, 1].astype(float),
                "widepool": np.load(DEST / f"widepool{suffix}-moving.npy").mean(0),
            }
            if study not in (
                "surprise",
                "innovation",
                "bridge",
                "audit",
                "retrieve",
                "terms",
                "risk",
                "contrast",
                "ties",
                "scale",
                "habitcheck",
                "content",
                "combine",
                "smooth",
                "rebuild",
                "adapter",
                "anticipate",
                "conditional",
                "edge",
                "spatial",
                "flow",
                "chronology",
                "recent",
                "leader",
                "contest",
                "centered",
                "severity",
                "marginal",
                "scenario",
                "race",
                "ending",
                "timed",
                "full",
                "trade",
                "credit",
                "second",
                "shared",
                "equipment",
                "kitvalue",
                "ring",
                "draft",
                "exposure",
                "focus",
                "readywin",
                "cueaim",
                "spotaim",
                "converge",
                "withdraw",
                "exact",
                "resolve",
                "chain",
                "relief",
                "amplify",
                "ablate",
                "transfer",
            ):
                for path in OUT.glob(f"{study}-{split}-*.npy"):
                    p[path.stem.split("-")[-1]] = np.load(path).mean(0)
                if study == "mask":
                    for key in ("person", "now", "five"):
                        p[key] = np.load(OUT / f"value-{split}-{key}.npy").mean(0)
                p["prior"] = p["person"][prev]
                if study == "value":
                    p["hard"] = np.load(OUT / f"short-{split}-person.npy").mean(0)
            else:
                p.update(dict(np.load(OUT / f"{study}-{split}-local.npz")))
            for row in report[report.split == split].itertuples():
                frame = groups[row.sample]
                ix = dev.index.get_indexer(frame.index)
                assert (ix >= 0).all() and len(ix) == row.windows
                scores = []
                for mode in [row.control, row.recipe]:
                    v = p[mode][ix]
                    assert v.min() >= 0 and v.max() <= 1
                    error = frame.assign(loss=(v - frame.win.to_numpy()) ** 2)
                    if row.sample == "quiet":
                        scores.append(error.loss.mean())
                    else:
                        scores.append(
                            error.groupby(["series", "demo", "round"]).loss.mean().groupby(level=0).mean().mean()
                        )
                np.testing.assert_allclose(scores, [row.reference, row.brier], atol=1e-9)
                np.testing.assert_allclose(scores[0] - scores[1], row.gain, atol=1e-9)
        print("Verified", study, len(report))


if __name__ == "__main__":
    main()
