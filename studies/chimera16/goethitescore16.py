"""Goethite. Score the named response and the chance of surviving it.

Primary comparisons at preplant wound +2 s are Chain against Direct
on the complete sequence and Hit against its own direct conditional
response model on the trader's identity. Use Tantalite's integrated
first-kill margin for every Follow variant. Given the first death,
Uniform preserves the probability of a trade and survival but spreads
it over the other live teammates. Conditional scores restricted to
realized first gun deaths are diagnostics, never deployable triggers.
Development only. Paired series intervals condition on fixed fits.
"""

import numpy as np
import pandas as pd
from braunitestage16 import CACHE
from columbitescore16 import loss
from goethitechain16 import FILE as CHAIN
from goethitechain16 import SLOT, outcomes
from goethitehit16 import FILE as HIT
from goethitehit16 import response
from smithsonitescore16 import OUT, B, assess, development, gather, sample, screen
from tantalitefire16 import FILE as KILL

FILE = CACHE / "goethitescore-replay-local.npz"


def forecasts(z, s):
    with np.load(CHAIN) as f:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(f[k], z[k])
        for name in f.files:
            if name.startswith(s + "_"):
                yield "first", name[len(s) + 1 :], f[name][:, :550].reshape(-1, 50, 11)
    margin = gather(KILL, z, s)["full"][:, :, 3:5].sum(2)
    with np.load(HIT) as f:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(f[k], z[k])
        for name in f.files:
            if name.startswith(s + "_"):
                q = f[name][:, :, :11] * margin[:, :, None]
                yield "reply", name[len(s) + 1 :], q
    valid = z["live"][:, SLOT] & (B[:, None] != SLOT)
    with np.load(HIT) as f:
        q = f[s + "_hit"][:, :, :11] * margin[:, :, None]
    joints = q[:, :, :10].reshape(-1, 50, 5, 2)
    base = valid[:, :, :, None] / valid.sum(2, keepdims=True)[:, :, :, None].clip(1)
    uniform = joints.sum(2, keepdims=True) * base
    v = np.concatenate([uniform.reshape(-1, 50, 10), q[:, :, 10:]], axis=2)
    np.testing.assert_allclose(v.sum(2), margin, atol=1.0e-6)
    yield "reply", "uniform", v


def summary(v, idx):
    n = len(v)
    kill = v.sum(2)
    none = 1 - kill.sum(1)
    a = v[:, :, :10].reshape(n, 50, 5, 2)
    named = np.stack([a[:, B < 5].sum(1), a[:, B >= 5].sum(1)], 1).reshape(n, 10, 2)
    event = named.sum(1)
    trade = event.sum(1)
    q = v.reshape(n, -1)
    full = 1 + none**2 + (q * q).sum(1) - 2 * np.where(idx == 550, none, q[np.arange(n), idx.clip(max=549)])
    ok = idx != 550
    branch = v[np.arange(n)[ok], idx[ok] // 11]
    given = branch / branch.sum(1, keepdims=True).clip(1.0e-25)
    return dict(
        full=full,
        kill=np.c_[kill, none],
        actor=np.c_[named.sum(2), 1 - trade],
        survive=np.c_[named[:, :, 0], 1 - event[:, 0]],
        trade=trade,
        safe=event[:, 0],
        lost=event[:, 1],
        given=given,
        trade_given=1 - given[:, 10],
        safe_given=given[:, ::2][:, :5].sum(1),
    )


def main():
    z = sample()
    frame = development()[0].iloc[z["r"]].reset_index(drop=True)
    idx = outcomes(z)
    obs = np.zeros((len(idx), 551), "f")
    obs[np.arange(len(idx)), idx] = 1
    truth = summary(obs[:, :550].reshape(-1, 50, 11), idx)
    np.testing.assert_array_equal(truth["trade"], z["trade"])
    np.testing.assert_array_equal(truth["actor"].argmax(1), np.where(z["trade"], z["back"], 10))
    valid = idx != 550
    assert len(idx) == 13169 and valid.sum() == 4186
    hidden = screen(z)
    save = {k: z[k] for k in ("r", "tick")}
    rows = []
    targets = response(z)
    for s in ("strict", "teams", "maps"):
        preds = {"first": {}, "reply": {}}
        for kind, name, q in forecasts(z, s):
            item = summary(q, idx)
            preds[kind][name] = item
            if s == "strict" and name in ("chain", "hit"):
                for k in ("actor", "survive", "kill", "trade", "safe"):
                    save[name + "_" + k] = item[k]
        for kind, key in (("first", "chain"), ("reply", "hit")):
            bucket = preds[kind]
            if kind == "reply":
                bucket["chain"] = preds["first"]["chain"]
            loss(rows, z, frame, s, kind + "_sequence", {k: h["full"] for k, h in bucket.items()}, key)
            for task in ("kill", "actor", "survive", "trade", "safe", "lost", "given", "trade_given", "safe_given"):
                conditional = "given" in task
                m = valid if conditional else np.ones(len(idx), bool)
                pred = {k: v[task] for k, v in bucket.items()}
                assess(rows, dict(r=z["r"][m]), frame.iloc[m], s, kind + "_" + task, truth[task], pred, [key])
                if s == "strict" and task in ("actor", "safe", "trade"):
                    assess(
                        rows,
                        dict(r=z["r"][hidden]),
                        frame.iloc[hidden],
                        s,
                        kind + "_hidden_" + task,
                        truth[task][hidden],
                        {k: v[hidden] for k, v in pred.items()},
                        [key],
                    )
        if s == "strict":
            for k, t in targets.items():
                back = z["trade"]
                same = back & (z["back"] % 5 == t)
                print(k, "same,other,none", same.sum(), (back & ~same & (t < 5)).sum(), (back & (t == 5)).sum())
                rows.append(
                    dict(
                        split=s,
                        scope="diagnostic",
                        task="same_" + k,
                        n=back.sum(),
                        observed=same.sum() / back.sum(),
                        same=same.sum(),
                        other=(back & ~same & (t < 5)).sum(),
                        absent=(back & (t == 5)).sum(),
                    )
                )
        print(s, len(rows), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "goethitescore.csv", index=False, float_format="%.9f")
    np.savez_compressed(FILE, **save)


if __name__ == "__main__":
    main()
