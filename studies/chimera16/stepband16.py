"""Retrospective sight-obstructed turns with matched step and quiet controls.

Same map and listener side. No replacement within a comparison, different
rounds. Match prior movement, initial angle and height. For step-vs-step,
match distance to the nominal radius, not distance to the source.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from scipy.spatial import cKDTree


def match(x, y, tight):
    columns = ["source", "listener", "angle", "pre", "height", "edge"]
    scale = np.array([25, 25, 15, 10, 75, 80] if tight else [40, 40, 25, 20, 125, 125])
    left = []
    right = []
    for key, z in x.groupby(["map", "ct"]):
        alt = y[(y["map"] == key[0]) & (y.ct == key[1])]
        if alt.empty:
            continue
        a = z[columns].to_numpy() / scale
        b = alt[columns].to_numpy() / scale
        candidates = cKDTree(a).sparse_distance_matrix(cKDTree(b), 1, p=np.inf, output_type="ndarray")
        i, j = candidates["i"], candidates["j"]
        allow = z.round_id.to_numpy()[i] != alt.round_id.to_numpy()[j]
        i, j = i[allow], j[allow]
        used = set()
        taken = set()
        for k in np.argsort(((a[i] - b[j]) ** 2).sum(1), kind="stable"):
            if i[k] in used or j[k] in taken:
                continue
            used.add(i[k])
            taken.add(j[k])
            left.append(z.index[i[k]])
            right.append(alt.index[j[k]])
    return left, right


def main():
    dev = load_forecasts()[0]
    names = dev[["series", "demo", "map"]].drop_duplicates()
    df = pd.read_pickle(OUT / "steporient-local.pkl").merge(names, on=["series", "demo"], how="left", validate="m:1")
    assert df["map"].notna().all()
    df["round_id"] = df.groupby(["series", "demo", "round"]).ngroup()
    df["edge"] = abs(df.distance - 1100)
    rows = []
    for flag, m in [
        ("prior", df.hidden),
        ("blocked", df.stays),
        ("quiet", df.stays & df.nofire),
        ("long", df.stays & df.nofire & df.quiet),
    ]:
        for width in (150, 300):
            d = df[m & (df.edge <= width) & (df.listener <= 350) & (df.source <= 350)]
            inside = d[d.distance <= 1100]
            outside = d[d.distance > 1100]
            for label, x, y in [
                ("across", inside[inside.step], outside[outside.step]),
                ("inside", inside[inside.step], inside[~inside.step]),
                ("outside", outside[outside.step], outside[~outside.step]),
            ]:
                for tight in (False, True):
                    i, j = match(x, y, tight)
                    if not i:
                        continue
                    a = df.loc[i].reset_index(drop=True)
                    b = df.loc[j].reset_index(drop=True)
                    assert (a["map"] == b["map"]).all() and (a.ct == b.ct).all()
                    change = a.post - b.post - (a.pre - b.pre)
                    by = change.groupby(a.series).mean()
                    row = dict(
                        sample=flag,
                        width=width,
                        comparison=label,
                        strict=tight,
                        pairs=len(i),
                        rounds=a.round_id.nunique(),
                        series=len(by),
                        positive=(by > 0).sum(),
                        maps=a["map"].nunique(),
                        post=a.post.mean(),
                        control=b.post.mean(),
                        adjusted=change.mean(),
                        listener_gap=abs(a.listener - b.listener).mean(),
                        source_gap=abs(a.source - b.source).mean(),
                    )
                    for v in ["previous", "pre", "early", "middle", "late", "post", "gain"]:
                        row[v + "_gap"] = (a[v] - b[v]).mean()
                    rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "stepband.csv", index=False)
    print(out[out.strict & (out.width == 300)].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
