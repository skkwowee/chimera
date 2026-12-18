"""Sensitivity of freeze loadout correction to score composition, without refitting.

Reweight series and rounds equally in each scope. Map removal conditions those
weights. Series numbers are anonymous ranks across development. Paired scopes
retain only rounds with at least two forecasts.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from order16 import weights


def main():
    d = load_forecasts()[0].reset_index(drop=True)
    group = d.groupby(["series", "demo", "round"])
    first = d.seconds.eq(group.seconds.transform("min")).to_numpy()
    repeated = group.seconds.transform("size").gt(1).to_numpy()
    sid = d.groupby("series").ngroup().to_numpy()
    rnd = group.ngroup().to_numpy()
    assert first.sum() == len(np.unique(rnd))
    pistol = d["round"].isin([1, 13]).to_numpy()
    y = d.win.to_numpy()
    reference = pd.read_csv(OUT / "freezemix.csv")
    rows = []
    for split in ("teams", "maps"):
        raw = np.load(OUT / f"freezescore-{split}-local.npz")
        z = np.load(OUT / f"phasepatch-{split}-local.npz")["clock"]
        p = (z + 0.5 * (raw["freeze_weapons"] - raw["both"])).clip(0, 1)
        gain = (z - y) ** 2 - (p - y) ** 2
        expected = reference.query(
            "split == @split and control == 'both' and model == 'freeze_weapons' and reference == 'clock'"
        )
        np.testing.assert_allclose(weights(d) @ gain, expected.gain.item(), atol=1e-10)
        for name, mask in dict(
            all=np.ones(len(d), bool),
            first=first,
            paired_first=first & repeated,
            later=~first,
            pistol=pistol,
            other=~pistol,
        ).items():
            w = np.zeros(len(d))
            w[mask] = weights(d[mask])
            score = w @ gain
            num = np.bincount(sid, weights=w * gain)
            mass = np.bincount(sid, weights=w)
            assert (mass > 0).all()
            omit = (score - num) / (1 - mass)
            by_series = num / mass
            rows.append(
                dict(
                    split=split,
                    scope=name,
                    windows=mask.sum(),
                    rounds=np.unique(rnd[mask]).size,
                    series=len(mass),
                    positive=(num > 0).sum(),
                    gain=score,
                    median=np.median(by_series),
                    omit_min=omit.min(),
                    omit_max=omit.max(),
                    omit_top2=(score - np.sort(num)[-2:].sum()) / (1 - 2 / len(num)),
                )
            )
            if name != "all":
                continue
            for kind, index in [("map", d["map"].to_numpy()), ("series", sid)]:
                for key in np.unique(index):
                    use = index == key
                    total = w[use].sum()
                    value = w[use] @ gain[use]
                    rows.append(
                        dict(
                            split=split,
                            scope=f"{kind}_{key}",
                            windows=use.sum(),
                            rounds=np.unique(rnd[use]).size,
                            series=np.unique(sid[use]).size,
                            gain=value / total,
                            contribution=value,
                            omit=(score - value) / (1 - total),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "freezinfluence.csv", index=False)
    print(out[out.positive.notna()].round(6).to_string(index=False))
    for name, g in out.groupby("split"):
        for kind in ["map", "series"]:
            sub = g[g.scope.str.startswith(kind + "_")]
            print(
                name,
                kind,
                sub.nlargest(2, "contribution")[["scope", "gain", "contribution", "omit"]]
                .round(6)
                .to_string(index=False),
                sub.nsmallest(1, "contribution")[["scope", "gain", "contribution", "omit"]]
                .round(6)
                .to_string(index=False),
            )


if __name__ == "__main__":
    main()
