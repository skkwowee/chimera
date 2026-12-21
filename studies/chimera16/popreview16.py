"""Clip selection and offline flash desk. Keep the generated file local.

The opening forecast sees only detonation-time inputs. The next forecast
is reissued at tick 32 on unchanged-HP preplant scenes. It keeps the
original 128-tick deadline. Its before control is refitted on the same
survivors and is not an actual forecast issued at time zero.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from fusedesk16 import footprint
from gapdouble16 import setup
from history16 import OUT, development


def forecasts(split, targets):
    with np.load(OUT / f"popfire-{split}-local.npz") as z:
        sel = z["sel"]
        np.testing.assert_array_equal([z["r"], z["tick"]], [targets[k][sel] for k in ("r", "tick")])
        start = z["full"]
    with np.load(OUT / f"popfollow-{split}-local.npz") as z:
        idx = np.searchsorted(sel, z["sel"])
        np.testing.assert_array_equal(sel[idx], z["sel"])
        np.testing.assert_array_equal([z["r"], z["tick"]], [targets[k][sel[idx]] for k in ("r", "tick")])
        after = np.full_like(start, np.nan)
        after[idx] = z["current"]
        base = np.full_like(start, np.nan)
        base[idx] = z["before"]
    return sel, start, after, base


def stats(split, targets, d):
    sel, start, after, base = forecasts(split, targets)
    r, who, helper, delay, emit = [targets[k][sel] for k in ("r", "who", "helper", "reply", "emit")]
    ref = pd.read_csv(OUT / "popcall.csv")
    rows = []
    for stage, matrix in (("pop", start), ("before", base), ("update", after)):
        valid = np.isfinite(matrix).all(1)
        elapsed = 0 if stage == "pop" else 32
        names = who // 5 * 5 + matrix[:, :5].argmax(1)
        correct = names == helper
        for scope in ("all", "quiet"):
            eligible = valid if scope == "all" else valid & (emit[:, :, 0] > 32).all(1)
            if stage == "pop" and scope == "quiet":
                continue
            for cut in (0.1, 0.25, 0.5):
                options = np.flatnonzero(eligible & (matrix[:, :5].max(1) >= cut))
                ix = options[np.unique(r[options], return_index=True)[1]]
                if len(ix) == 0:
                    continue
                true = ix[correct[ix]]
                p = matrix[ix, :5].max(1)
                lag = delay[true] - elapsed
                assert (lag > 0).all()
                shots = emit[true, names[true], 0] - elapsed
                diff = setup(d, r[ix])(correct[ix] - p)
                row = dict(
                    split=split,
                    stage=stage,
                    scope=scope,
                    cut=cut,
                    rounds=len(np.unique(r[eligible])),
                    calls=len(ix),
                    prob=p.mean(),
                    hits=len(true),
                    rate=len(true) / len(ix),
                    false=len(ix) - len(true),
                    half=(lag >= 32).sum(),
                    before_fire=((shots >= 32) & (shots <= lag)).sum(),
                    median_ticks=np.median(lag) if len(true) else np.nan,
                    **diff,
                )
                if stage == "pop":
                    ck = ref.query("split==@split and scope=='all' and cutoff==@cut").iloc[0]
                    assert (ck.calls, ck.correct, ck.half) == (len(ix), len(true), row["half"])
                rows.append(row)
    return rows


def deck(d, split, targets, g, log):
    sel, start, after, _ = forecasts(split, targets)
    cards = []
    answers = []
    for j, k in enumerate(sel):
        r, tick = int(g["r"][k]), int(g["tick"][k])
        f = d.iloc[r]
        lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
        q = log[lo:hi].copy()
        q[:, 1] -= tick
        q = q[(q[:, 1] > 0) & (q[:, 1] <= 128) & (q[:, 4] == 1) & (q[:, 5] <= 1)]
        x = g["x"][k]

        def pose(m, x=x):
            return np.rint(x[m, :, :6]).astype(int).tolist()

        onset = np.flatnonzero(targets["new"][k])
        cards.append(
            dict(
                r=r,
                tick=tick,
                round=int(f["round"]),
                map=f["map"],
                match=" vs ".join(a.replace("-", " ").upper() for a in f.pair.split("|")),
                xyz=np.rint(g["xyz"][k]).astype(int).tolist(),
                who=int(g["who"][k]),
                p=start[j].tolist(),
                initial=pose(4),
                onset=[[int(i), round(float(x[4, i, 14]), 2)] for i in onset],
            )
        )
        answers.append(
            dict(
                update=after[j].tolist() if np.isfinite(after[j]).all() else None,
                later=pose(6),
                events=q[:, [1, 2, 3, 5, 6]].tolist(),
                helper=int(targets["helper"][k]),
                target=int(targets["target"][k]),
                delay=int(targets["reply"][k]),
                win=int(f.win),
            )
        )
    return dict(cards=cards, answers=answers)


def main():
    d = development()[0]
    with np.load(OUT / "popgrid-local.npz") as z:
        g = dict(z)
    with np.load(OUT / "popfire-targets-local.npz") as z:
        targets = dict(z)
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    rows = [row for split in ("maps", "teams", "extra") for row in stats(split, targets, d)]
    report = pd.DataFrame(rows)
    report.round(7).to_csv(OUT / "popreview.csv", index=False)
    print(report.query("cut==.25 and split!='teams'").round(4).to_string(index=False))
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    decks = {split: deck(d, split, targets, g, log) for split in ("maps", "extra")}
    assert [len(v["cards"]) for v in decks.values()] == [1306, 1733]
    for tick in (182198, 67864, 7839):
        assert sum(c["tick"] == tick for c in decks["maps"]["cards"]) == 1
    areas = {m: footprint(m) for m in sorted(d["map"].unique())}
    assert template.count("__FLASH_DATA__") == 1
    payload = json.dumps(dict(decks=decks, areas=areas), separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    dst = OUT / "dueldesk_local" / "flash.html"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(template.replace("__FLASH_DATA__", payload), encoding="utf-8")
    print(dst, len(payload))


if __name__ == "__main__":
    main()
