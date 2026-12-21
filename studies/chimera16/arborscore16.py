"""Development-only team forecasts after gun injuries. Lower loss is better.

Each pause is scored once per injury. Same-round updates share series
weights in the uncertainty calculation. Team competition combines
helper and timing outcomes including no unique response. Compare the
full law with individual forecasts combined using independent clocks,
a fixed half mix, an exploratory switch (separate forecasts on possible
contact, half separate and half Simple elsewhere), and uniform assignment given unchanged incidence.
The end comparison uses the direct head unless marked chain. Separate
conditional rank checks include only observed unique actions and are
never used in alert selection. Intervals keep model selection fixed.
"""

import numpy as np
import pandas as pd
from arborgrid16 import FILE
from arbornet16 import MAIN, MORE, SPLITS, TEST, path
from arborpool16 import path as poolpath
from history16 import OUT, development
from shoalscore16 import checks


def pick(g, mask, score):
    k = np.flatnonzero(mask)
    k = k[np.lexsort((g["e"][k], -score[k], g["clock"][k], g["r"][k]))]
    return k[np.unique(g["r"][k], return_index=True)[1]]


def loss(p, y):
    return np.square(p - np.eye(p.shape[-1])[y]).sum(1)


def byplayer(p):
    return np.c_[p[:, :16].reshape(-1, 4, 4).sum(2), p[:, 16]]


def scores(z, m):
    p = m["shot"]
    clocks = np.c_[p[:, :16].reshape(-1, 4, 4).sum(1), p[:, 16]]
    return dict(
        shot=loss(p, z["shot"]),
        who=loss(byplayer(p), z["who"]),
        timing=loss(clocks, np.where(z["who"] == 4, 4, z["shot"] % 4)),
        counter=loss(m["counter"], z["counter"]),
        trade=loss(m["trade"], z["trade"]),
        win=(m["win"] - z["end"] % 2) ** 2,
        death=(m["death"] - z["end"] // 2) ** 2,
    )


def outcome(a, z):
    return dict(
        end=loss(a, z["end"]), win=(a[:, 1::2].sum(1) - z["end"] % 2) ** 2, death=(a[:, 2:].sum(1) - z["end"] // 2) ** 2
    )


def check(s, rows, d, g):
    with np.load(poolpath(s)) as f:
        p = dict(f)
    ids = p["ids"]
    z = {k: v[ids] for k, v in g.items()}
    frame = d.iloc[z["r"]].reset_index(drop=True)
    n = len(ids)
    bank = {}
    tail = {}
    responses = {}

    def forecast(prefix):
        return {k: p[prefix + k] for k in ("shot", "counter", "trade", "win", "death")}

    bank["broad"] = forecast("base_")
    bank["pool"] = forecast("")
    match = (z["who"] < 4) & (z["reply"] < 8) & (z["who"] == z["reply"] % 4)
    pairs = [("broad", "pool"), ("pool", "joint"), ("solo", "joint"), ("direct", "joint"), ("pool", "mix")]
    for key in MAIN + MORE + (TEST if s == "strict" else ()):
        with np.load(path(s, key)) as f:
            np.testing.assert_array_equal(f["idx"], ids)
            a = {k: f[k].astype(float) for k in f.files}
        head = a["head"]
        tail[key] = outcome(head, z)
        if key == "winner":
            continue
        if key in TEST + MORE:
            pairs.append((key, "joint"))
        bank[key] = dict(
            shot=a["shot"],
            counter=a["person"][:, 0],
            trade=a["person"][:, 1],
            win=head[:, 1::2].sum(1),
            death=head[:, 2:].sum(1),
        )
        if key in ("simple", "direct"):
            continue
        if key == "joint":
            tail["chain"] = outcome(a["end"], z)
        if key == "average":
            tail["avgchain"] = outcome(a["end"], z)
        trade = a["reply"][:, 4:8]
        responses[key] = dict(
            reply=loss(a["reply"], z["reply"]),
            same=(a["same"] - match) ** 2,
            trade=loss(np.c_[trade, 1 - trade.sum(1)], z["trade"]),
            trade_win=(a["trade_win"] - ((z["trade"] < 4) & (z["end"] % 2 == 1))) ** 2,
            trade_live=(a["trade_live"] - ((z["trade"] < 4) & (z["end"] < 2))) ** 2,
        )
    bank["mix"] = {k: (bank["pool"][k] + bank["joint"][k]) * 0.5 for k in bank["pool"]}
    if s == "strict":
        np.testing.assert_array_equal(ids, np.arange(len(g["r"])))
        np.savez(OUT / "arborcalls-local.npz", ids=ids, **bank["mix"])
    bank["switch"] = {
        k: np.where(seen_mask, bank["pool"][k], (bank["pool"][k] + bank["simple"][k]) * 0.5)
        for k in bank["pool"]
        for seen_mask in [z["seen"].any(1) if k in ("win", "death") else z["seen"].any(1)[:, None]]
    }
    pairs.extend([("mute", "simple"), ("direct", "simple"), ("pool", "average"), ("pool", "switch"), ("mix", "switch")])
    book = {k: scores(z, m) for k, m in bank.items()}
    mix = bank["mix"]
    share = z["valid"] / z["qty"][:, None]
    sh = mix["shot"][:, :16].reshape(-1, 4, 4).sum(1)
    flat = dict(mix, shot=np.c_[(sh[:, None] * share[:, :, None]).reshape(n, 16), mix["shot"][:, 16]])
    for k in ("counter", "trade"):
        flat[k] = np.c_[share * (1 - mix[k][:, 4:]), mix[k][:, 4]]
    book["equal"] = scores(z, flat)
    multi = z["qty"] > 1
    seen = z["seen"].any(1)
    first = np.zeros(n, bool)
    first[pick(z, multi, np.zeros(n))] = True
    for name, mask in [("all", np.ones(n, bool)), ("contact", seen), ("multiple", multi), ("first", first)]:
        tests = pairs if name in ("all", "contact") else pairs[:5] + pairs[-2:]
        if name in ("multiple", "first"):
            tests = tests + [("equal", "mix")]
        checks(rows, s, frame, name, book, tests, mask, "clock")
        if name not in ("all", "contact"):
            continue
        tp = [
            ("direct", "joint"),
            ("joint", "chain"),
            ("direct", "chain"),
            ("chain", "avgchain"),
            ("average", "avgchain"),
        ]
        if "winner" in tail:
            tp.append(("winner", "chain"))
        checks(rows, s, frame, "end_" + name, tail, tp, mask, "clock")
        tests = [
            (k, "joint") for k in ("solo", "mute", "average", "flat", "untimed", "rotate", "plain") if k in responses
        ]
        checks(rows, s, frame, "reply_" + name, responses, tests, mask, "clock")
    for k in ("who", "counter", "trade"):
        target = z[k]
        rank = {"nearest": dict(error=(z["gap"].argmin(1) != target) * 1.0), "random": dict(error=1 - 1 / z["qty"])}
        for key in ("pool", "joint", "mix", "direct", "solo"):
            p0 = byplayer(bank[key]["shot"]) if k == "who" else bank[key][k]
            rank[key] = dict(error=(p0[:, :4].argmax(1) != target) * 1.0)
        tests = [(a, "mix") for a in rank if a != "mix"]
        for tag, mask in [("given_", multi), ("seen_", multi & seen)]:
            checks(rows, s, frame, tag + k, rank, tests, mask & (target < 4), "clock")
    print(s, n, flush=True)


def main():
    rows = []
    d = development()[0]
    with np.load(FILE) as f:
        g = dict(f)
    for s in SPLITS:
        check(s, rows, d, g)
    pd.DataFrame(rows).to_csv(OUT / "arborscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
