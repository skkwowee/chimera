"""Calibrate late first-victim alerts with early deaths retained as negatives."""

import numpy as np
import pandas as pd
from crocoiteeuclasereednet16 import rotate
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
from crocoiteeuclasesablenet16 import local


def forecasts(f, lead, rate, split, h, margin, live):
    _, prior = baseline(rate, h)
    # Exclude earlier deaths. All intervals are integrated from h.
    end = h + margin - 1
    exposure = (np.clip(end - 32 * np.arange(4), 0, 32) - np.clip(h - 32 * np.arange(4), 0, 32)) / 32
    early = next_death(rate * exposure, np.full(len(rate), 128))
    ref = (prior - early).clip(0, 1)
    k = split + "_" + str(h) + "_" + str(margin) + "_"
    surv = (1 - early.sum(1, keepdims=True)).clip(1e-10)
    late = ref / surv

    def refresh(p, stage, tag="sequence", w=0.5):
        return adjust(p, f[k + stage + "_" + tag], f[k + stage + "_old"], w)

    def join(e, l):
        p = (1 - e.sum(1, keepdims=True)) * l
        assert np.isfinite(p).all() and (p.sum(1) <= 1 + 1e-7).all()
        return p

    np.testing.assert_allclose(join(early, late), ref, atol=1e-8)
    front = refresh(early, "early")
    back = refresh(late, "late")
    rot = rotate(live)
    wrong = back[np.arange(len(rot))[:, None], rot]
    conditional = late / late.sum(1, keepdims=True).clip(1e-12)
    identity = back / back.sum(1, keepdims=True).clip(1e-12)
    return dict(
        prior=ref,
        previous=adjust(ref, lead[k + "sequence"], lead[k + "old"], 0.5),
        gate=join(front, late),
        tail=join(early, back),
        both=join(front, back),
        wrong=join(front, wrong),
        name=join(front, identity * late.sum(1, keepdims=True)),
        mass=join(front, conditional * back.sum(1, keepdims=True)),
        soft=join(front, refresh(late, "late", w=0.25)),
        strong=join(refresh(early, "early", w=1), back),
        fullgate=join(refresh(early, "early", w=1), late),
        state=join(refresh(early, "early", "now"), refresh(late, "late", "now")),
        raw=join(f[k + "early_sequence"], f[k + "late_sequence"]),
    )


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(file("lead")) as lead, np.load(local("net")) as f, np.load(old("gradient")) as g:
        for split in SPLITS:
            for h in CLOCKS:
                _, keep = matched(b, a, split, h)
                groups = units(dict(r=ids), r, dict(all=keep))
                for margin in (16, 32):
                    pred = forecasts(f, lead, g[split] * 1.025, split, h, margin, a["live"])
                    y = dict(a, y=a["y"] & ((a["lag"] - h) >= margin)[:, None])
                    values = {name: costs(y, p) for name, p in pred.items()}
                    for ref in ("prior", "both"):
                        score(rows, d, groups, split, f"{h}plus{margin}", values, NAMES, ref)
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasesablescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
