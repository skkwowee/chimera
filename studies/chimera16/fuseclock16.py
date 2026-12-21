"""Full-tick postplant outcomes for development only.
Use tapclock16's parser for both pools. No future labels in plant-time inputs.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from tapclock16 import parse, sources


def file_for(key):
    old = OUT / "tapclock_v2_local" / (key + ".npz")
    return old if old.exists() else OUT / "fuseclock_local" / (key + ".npz")


def rounds(d):
    for (series, demo), rows in d.groupby(["series", "demo"]):
        key = f"{series}_{demo}"
        first = rows.groupby("round", sort=False).head(1)
        rid = dict(zip(first["round"], first.index, strict=True))
        with np.load(file_for(key)) as z:
            for k, start, end in z["spans"]:
                x = z[f"x{k}"]
                e = z[f"e{k}"]
                assert len(x) == end - start + 1 == len(e)
                yield rid[k], start, z[f"bomb{k}"], x, e


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    (OUT / "fuseclock_local").mkdir(exist_ok=True)
    names = d.series.astype(str) + "/" + d.demo
    done = set()
    for path, name in sources():
        rows = d[names == name]
        if rows.empty:
            continue
        key = name.replace("/", "_")
        file = file_for(key)
        if not file.exists():
            tmp = file.with_suffix(".tmp.npz")
            parse(path, key, rows, tmp)
            tmp.replace(file)
            print(len(done), key, flush=True)
        done.add(name)
    assert done == set(names)
    records = []
    for r, tick, bomb, x, e in rounds(d):
        active = (x[:, 5:, 0] > 0) & (x[:, 5:, 1] > 0)
        assert not active[0].any()
        missing = (x == 0).all((1, 2))
        attempts = np.flatnonzero(active.any(1))
        t = int(attempts[0]) if len(attempts) else -1
        ct = active[t].argmax() + 5 if t >= 0 else -1
        alive = x[0, :, 0] > 0
        records.append(
            dict(
                r=r,
                tick=tick,
                ct=ct,
                wait=t,
                end=len(x) - 1,
                bomb=bomb,
                early=t >= 0 and t <= 1280,
                both=alive[:5].any() and alive[5:].any(),
                contact=t >= 0 and (x[t, :5, 0] > 0).any(),
                missing=missing.sum(),
                begins=e[:, :, 0].sum(),
                completed=e[:, :, 2].any(),
                ctwin=1 - int(d.win.iloc[r]),
            )
        )
    df = pd.DataFrame(records).sort_values("r")
    assert df.r.is_unique
    np.savez_compressed(
        OUT / "fuseclock-local.npz",
        bomb=np.stack(df.bomb),
        **{k: df[k].to_numpy() for k in ("r", "tick", "ct", "wait", "end", "contact", "completed", "both")},
    )
    df["pool"] = np.where(df.r < n, "core", "extra")
    df["any_start"] = df.wait >= 0
    df["complete_missing"] = df.completed & ~df.any_start
    out = (
        df.groupby(["pool", "both"])
        .agg(
            n=("r", "size"),
            **{
                k: (k, "sum")
                for k in (
                    "any_start",
                    "early",
                    "contact",
                    "missing",
                    "begins",
                    "completed",
                    "ctwin",
                    "complete_missing",
                )
            },
        )
        .reset_index()
    )
    out.to_csv(OUT / "fuseclock.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
