"""Tupelo scores. Development only. Lower losses are better.

Primary is the same injury-weighted six-state Brier as Salal. The later
target Far starts at +80 ticks (one full second after the +16 pause).
All earlier first hits map to none. No eligibility based on future action.
Timing adds two extra sets of five names for the three time windows.
For this joint forecast count hits already observed by the pause as
no future first hit. Player scores average over survivors within each
active pause, then pauses equally. No actor score across different
pause times. Series intervals hold the fitted predictions fixed.
"""

import numpy as np
import pandas as pd
import salalplus16
from cedarview16 import first
from history16 import OUT, development
from rotateroute16 import bootstrap
from salalscore16 import open_cases
from salalscore16 import read as salal
from tupelonet16 import BANK, FILE, MAIN, SPLITS, TEST, path, targets


def read(t, s, key):
    with np.load(path(s, key)) as f:
        for k in ("r", "e"):
            np.testing.assert_array_equal(f[k], t[k])
        return f["pred"].astype(float)


def name(t, cut):
    return np.where(t["first"] >= cut, t["name"], 5)


def six(p):
    return np.c_[p, 1 - p.sum(1)]


def summed(y, p):
    return ((np.eye(p.shape[-1])[y] - p) ** 2).sum(-1)


def laws(p):
    actor = p[:, 21:].reshape(len(p), 10, 10)
    return dict(
        named=six(p[:, 5:10] + p[:, 10:15]),
        far=six(p[:, 10:15]),
        timing=p[:, :16],
        fate=p[:, 16:20],
        trade=p[:, 19],
        win=p[:, 20],
        opening=actor[:, :, :3],
        ending=actor[:, :, 3:9],
        death=actor[:, :, 6:9].sum(2),
        safe=actor[:, :, 5],
        quietshot=actor[:, :, 9],
    )


def error(t, h, p, key):
    q = laws(p)
    start = key.startswith("start")
    cut = 0 if start else 16
    phase = np.searchsorted([32, 79, 128], t["first"])
    label = np.where((phase < 3) & (t["first"] > cut), phase * 5 + t["name"], 15)
    truth = targets(t, h, start)
    opening, ending, quiet, live = truth.transpose(2, 0, 1)

    def mean(loss):
        return (loss * live).sum(1) / live.sum(1).clip(1)

    return dict(
        named=summed(name(t, 33), q["named"]),
        far=summed(name(t, 80), q["far"]),
        any=((name(t, 33) == 5) - q["named"][:, 5]) ** 2,
        timing=summed(label, q["timing"]),
        fate=summed(t["outcome"], q["fate"]),
        trade=((t["outcome"] == 3) - q["trade"]) ** 2,
        win=(t["won"] - q["win"]) ** 2,
        opening=mean(summed(opening, q["opening"])),
        ending=mean(summed(ending, q["ending"])),
        death=mean(((ending >= 3) - q["death"]) ** 2),
        safe=mean(((ending == 2) - q["safe"]) ** 2),
        quietshot=mean((quiet - q["quietshot"]) ** 2),
    )


def main():
    with np.load(FILE) as f:
        t = dict(f)
    with np.load(BANK) as f:
        h = dict(f)
    d = development()[0]
    r = t["r"]
    k = np.arange(len(r))
    checks = dict(all=k, first=first(r, t["clock"], -k), open=k[open_cases(t)])
    player = {"opening", "ending", "death", "safe", "quietshot"}
    idx = {}
    boot = {}
    for stage, cut in (("start", 0), ("body", 2)):
        for scope, v in checks.items():
            loc = v[t["alive"][v, :, cut].any(1)]
            for actor, ix in [(True, loc), (False, v)]:
                g = scope, actor, stage
                idx[g] = ix
                boot[g] = bootstrap(d, r[ix])
    rows = []
    for s in SPLITS:
        strict = s == "strict"
        keys = MAIN + (TEST if strict else ())
        loss = {key: error(t, h, read(t, s, key), key) for key in keys}
        for key, old in (("motion", "motion"), ("motion0", "motion0")):
            p = salal(t, s, old, salalplus16)
            loss[key] = dict(
                named=summed(name(t, 33), p[:, :6]),
                fate=summed(t["outcome"], p[:, 12:16]),
                trade=((t["outcome"] == 3) - p[:, 15]) ** 2,
                win=(t["won"] - p[:, 16]) ** 2,
            )
        tests = [("body", k) for k in keys + ("motion",) if k not in ("body", "startcenter")] + [("start", "motion0")]
        if strict:
            tests += [("start", "startcenter")]
        for model, ref in tests:
            for scope in checks:
                if scope != "all" and (
                    not strict or model == "start" or ref not in ("center", "direct", "motion", "stationary")
                ):
                    continue
                for target, b in loss[ref].items():
                    if ref == "start" and (target in player or target == "timing"):
                        continue
                    if ref == "winner" and target != "win":
                        continue
                    if ref == "plain" and target in player:
                        continue
                    g = scope, target in player, model
                    ix = idx[g]
                    a = loss[model][target]
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            target=target,
                            model=model,
                            ref=ref,
                            n=len(ix),
                            pred=a[ix].mean(),
                            base=b[ix].mean(),
                            **boot[g]((b - a)[ix]),
                        )
                    )
    df = pd.DataFrame(rows)
    print(df[(df.target == "named") & (df.scope == "all")].to_string(index=False))
    df.to_csv(OUT / "tupeloscore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
