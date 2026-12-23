"""Audit order of gun damage and sampled recovery. One forecast per
candidate, without requiring any future opportunity or survival."""

import numpy as np
import pandas as pd
from crocoiteflashten16 import k
from crocoiteonairray16 import OUT, ROOT
from crocoitetakeafter16 import FILE as AFTER
from crocoitetakenet16 import FILE as PLAY
from crocoitetakenet16 import sample
from crocoitetakeray16 import FILE as RAY

FILE = ROOT.parent / "crocoitepreaimaudit-times-local.npz"
NAMES = [
    "first",
    "second",
    "tie",
    "clean",
    "reopen",
    "ready",
    "advantage",
    "then_first",
    "strict_first",
    "early_first",
    "absent_first",
    "give",
    "take",
    "dead",
    "kill",
    "trade",
    "traded",
    "help",
    "aligned",
]


def main():
    z = sample()
    with np.load(PLAY) as f:
        a = {key: f[key] for key in ("s", "p", "w", "v", "time", "q", "vacant")}
        y = f["y"]
    s, p, w, v, time, q, vacant = a.values()
    with np.load(RAY) as f:
        rows = np.flatnonzero(~z["view"][f["s"][f["q"]], 7, f["w"], f["p"][f["q"]]])
        np.testing.assert_array_equal(q, f["q"][rows])
        np.testing.assert_array_equal(w, f["w"][rows])
        move = f["moves"][rows]
    end = np.minimum(128, np.minimum(z["remaining"][s], z["plant"][s] - z["t"][s] - 1))
    assert (end >= 32).all()
    log = np.r_[k.events()["pair"], 10**18]

    def lag(i, j):
        clock = (100 * z["r"][s].astype(np.int64) + 10 * i + j) * 10**7 + z["t"][s]
        dt = log[np.searchsorted(log, clock + 32, "right")] - clock
        return np.where(dt <= end, dt, 999)

    give, take = lag(w, p), lag(p, w)
    np.testing.assert_array_equal(give < 999, y[:, 7])
    np.testing.assert_array_equal(take < 999, y[:, 8])
    first = give < take
    second = take < give
    tie = (give == take) & (give < 999)
    open_ = time < 999
    ix = np.flatnonzero(open_)
    post = np.zeros(len(s), bool)
    aligned = np.zeros((len(s), 2), bool)
    with np.load(AFTER) as f:
        for key in ("s", "p", "w", "v"):
            np.testing.assert_array_equal(a[key][ix], f[key])
        np.testing.assert_array_equal(time[ix], f["h"])
        post[ix] = f["y"][:, 6] > 0
        aligned[ix] = (f["aligned"] <= 5) & f["ready"]
    strict = first & open_ & (give > time)
    assert post[strict].all()
    early = first & open_ & (give <= time)
    absent = first & ~open_
    assert np.array_equal(first, strict | early | absent)
    labels = np.c_[
        first,
        second,
        tie,
        first & (take == 999),
        open_,
        aligned[:, 0],
        aligned[:, 0] & ~aligned[:, 1],
        post,
        strict,
        early,
        absent,
        y[:, 7:11],
        y[:, 13],
        y[:, 12],
        y[:, 18],
        aligned[:, 1],
    ].astype("f")
    a.update(y=labels, give=give, take=take, move=move, end=end)
    np.savez(FILE, **a)
    rows = []
    for scope, mask in dict(
        all=s >= 0,
        original=w == v,
        ally=w != v,
        returner=(w == v) & vacant,
        relief=(w != v) & vacant,
        handoff=y[:, 18] > 0,
    ).items():
        for name, keep in dict(all=s >= 0, opened=open_, none=~open_, post=post, strict=strict).items():
            j = np.flatnonzero(mask & keep)
            early_give = (give < 999) & (give <= time) & open_
            early_take = (take < 999) & (take <= time) & open_
            rows.append(
                dict(
                    scope=scope,
                    group=name,
                    n=len(j),
                    rounds=len(np.unique(z["r"][s[j]])),
                    early_give=early_give[j].sum(),
                    early_take=early_take[j].sum(),
                    same=((np.minimum(give, take) == time) & open_)[j].sum(),
                    prior_loss=(second & early_take)[j].sum(),
                    **dict(zip(NAMES, labels[j].sum(0), strict=True)),
                )
            )
    print(pd.DataFrame(rows).query("scope=='all'").to_string(index=False))
    pd.DataFrame(rows).to_csv(OUT / "crocoitepreaimaudit.csv", index=False)


if __name__ == "__main__":
    main()
