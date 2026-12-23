"""Calibrate late first-victim alerts with early deaths retained as negatives."""

import numpy as np
import pandas as pd
from crocoiteeuclasereedscore16 import (
    CLOCKS,
    NAMES,
    OUT,
    SPLITS,
    adjust,
    baseline,
    costs,
    file,
    load,
    matched,
    next_death,
    old,
    path,
    score,
    units,
)
from crocoiteeuclasereedtest16 import update


def forecasts(f, lead, rate, split, h, margin):
    _, prior = baseline(rate, h)
    # Exclude earlier deaths. All intervals are integrated from h.
    end = h + margin - 1
    exposure = (np.clip(end - 32 * np.arange(4), 0, 32) - np.clip(h - 32 * np.arange(4), 0, 32)) / 32
    early = next_death(rate * exposure, np.full(len(rate), 128))
    ref = (prior - early).clip(0, 1)
    k = split + "_" + str(h) + "_" + str(margin) + "_"
    cue = update(f, split, h, prior)["cue"]
    raw = lead[k + "sequence"]
    return dict(
        prior=ref,
        sequence=adjust(ref, raw, lead[k + "old"], 0.5),
        now=adjust(ref, lead[k + "now"], lead[k + "old"], 0.5),
        raw=raw,
        scaled=cue * (ref / prior.clip(1e-10)),
        anytime=cue,
    )


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(file("lead")) as lead, np.load(file("fit")) as f, np.load(old("gradient")) as g:
        for split in SPLITS:
            for h in CLOCKS:
                _, keep = matched(b, a, split, h)
                groups = units(dict(r=ids), r, dict(all=keep))
                for margin in (16, 32):
                    pred = forecasts(f, lead, g[split] * 1.025, split, h, margin)
                    y = dict(a, y=a["y"] & ((a["lag"] - h) >= margin)[:, None])
                    values = {name: costs(y, p) for name, p in pred.items()}
                    score(rows, d, groups, split, f"{h}plus{margin}", values, NAMES, "sequence")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasereedlate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
