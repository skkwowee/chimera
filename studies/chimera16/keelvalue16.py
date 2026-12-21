"""Score held joint combat predictions and train-weighted round values.

Compare the seven outcomes after an opening gun kill, with a separate
outside class for no unique opener, under two time windows and both
directions. Condition on a realized pair only to diagnose opener
survival. Round estimates integrate over all possible pairs. Score
by series, round and pause, then by pause alone and on fixed prefixes.
No model is told the length of a held round or the real shooter.

Cross unweighted and reweighted probability and payoff fits. In a
transfer test replace only the first pair by the previous forecast.
Identity compares role-sensitive prices for every nominated pair and
a within-team reassignment. Offset transfers only the change in round
log odds from training the sequence by round instead of by pause.
All tests are exploratory development diagnostics.
"""

import argparse

import numpy as np
import pandas as pd
from focalprice16 import forecast, readout
from history16 import OUT, development
from islevalue16 import full
from jettyearly16 import archive as source
from jettyscore16 import archive as directed
from keelnet16 import CHECKS, DEATH, KEYS, REPLY, SPLITS
from keelnet16 import path as gpu
from keelpay16 import path as prices
from keelpay16 import sample
from order16 import weights
from scipy.special import expit, logit
from tidetail16 import intervals


def path(split):
    return OUT / f"keelvalue-{split}-local.npz"


def join(j):
    return j.reshape(len(j), 2, 2, 25, 7).sum(3).reshape(len(j), 4, 7)


def metrics(p, j):
    side = j.reshape(len(j), 2, 2, 7).sum(1)
    return dict(
        pair=full(p.sum(1)),
        time=full(p),
        sequence=full(j),
        trade=side[:, :, REPLY == 2].sum((1, 2))[:, None],
        survive=side[:, :, ~DEATH].sum(2),
        fall=side[:, :, DEATH].sum(2),
        repeat=side[:, :, REPLY == 1].sum(2),
        returnkill=side[:, :, REPLY >= 2].sum(2),
    )


def odds(p):
    return logit(p.clip(1e-8, 1 - 1e-8))


def build(split):
    d = development()[0]
    z, code, _ = sample(d)
    with np.load(prices(split)) as f:
        v = dict(f)
    r = v["r"]
    ix = np.searchsorted(z["r"], r)
    np.testing.assert_array_equal(z["r"][ix], r)
    with np.load(source(split)) as f:
        np.testing.assert_array_equal(f["r"], r)
        shift = f["offset_weighted"]
        strength = (f["strength"] + 0.5 * f["tilt"] + 0.05).clip(0, 1)
        base = f["base"]
        direct = odds(f["direct"])
        rate = f["rate"]
    with np.load(OUT / f"jettyearly-{split}-win-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        bank = {
            k: f[k]
            for k in ["both200", "weighted_direction", "weighted", "weighted_passage", "weighted_state", "state"]
        }
    with np.load(directed(split)) as f:
        np.testing.assert_array_equal(f["r"], r)
        both = f["law_both200"][:, :50]
        smooth = f["law_smooth"][:, :50]
    pricing = readout(split)
    np.testing.assert_array_equal(pricing["r"], r)
    np.testing.assert_allclose(both.sum(1), rate, atol=1e-7)
    n = len(r)

    def adjust(p):
        return expit(base + shift + strength * (odds(p) - direct))

    def focal(m):
        return forecast(np.c_[m, 1 - m.sum(1)], pricing["values"])

    np.testing.assert_allclose(adjust(focal(both)), bank["weighted_direction"], atol=1e-7)
    event = code[ix]
    valid = event > 0
    target = np.eye(29)[event, 1:].reshape(n, 4, 7)
    u = np.flatnonzero(valid)
    tick = (z["delay"][ix[u], 0] >= 64).astype(int)
    slot = z["pos"][ix[u], 0]
    y = np.zeros((n, 2, 50))
    y[u, tick, slot] = 1
    truth = metrics(y, target)
    actual = DEATH[(event[u] - 1) % 7]
    records = {}

    def check(key, p, j):
        for task, t in metrics(p, j).items():
            records[task + "_" + key] = ((t - truth[task]) ** 2).sum(1)

    def price(j, key="full"):
        return (full(j) * v[key]).sum(1)

    def named(detail, tag):
        factor = v["role"][:, 1:].reshape(n, 2, 2, 1, 7)
        bonus = v[tag].reshape(n, 1, 2, 25, 1)
        gain = expit(factor + bonus).reshape(detail.shape)
        return expit(v["role"][:, 0]) * (1 - detail.sum((1, 2, 3))) + (detail * gain).sum((1, 2, 3))

    saved = {}
    for key in KEYS + (CHECKS if split == "strict" else ()):
        with np.load(gpu(split, key)) as f:
            np.testing.assert_array_equal(r, f["r"])
            np.testing.assert_array_equal(z["tick"][ix], f["tick"])
            p = f["q240"][:, 0].astype(float)
            j = f["joint240"].astype(float)
            check(key, p, j)
            if key in KEYS:
                detail = f["detail"].astype(float)
                np.testing.assert_allclose(join(detail), j, atol=2e-7)
                value = detail[u, tick, slot]
                down = value[:, DEATH].sum(1) / value.sum(1).clip(min=1e-20)
                records["conditional_" + key] = (down - actual) ** 2
        m = p.sum(1)
        hazard = m.sum(1)
        directlaw = m * rate[:, None] / hazard[:, None]
        bank["focal_" + key] = adjust(focal(directlaw))
        if key == "solo":
            continue
        bank[key] = price(j)
        if key not in KEYS:
            continue
        bank[key + "_first"] = price(j, "first")
        bank[key + "_sequence"] = price(j, "sequence")
        bank[key + "_natural"] = price(j, "clock")
        bank[key + "_sqrt"] = price(j, "root")
        bank[key + "_role"] = named(detail, "bonus")
        bank[key + "_wrong"] = named(detail, "wrong")
        if key == "round":
            for name, law in [("old", both), ("smooth", smooth), ("rate", directlaw)]:
                aligned = detail * (law / m.clip(min=1e-20))[:, None, :, None]
                np.testing.assert_allclose(aligned.sum((1, 3)), law, atol=2e-7)
                bank["transfer_" + name] = price(join(aligned))
                bank["identity_" + name] = named(aligned, "bonus")
                check("transfer_" + name, aligned.sum(3), join(aligned))
            bank["shift_role"] = expit(
                odds(bank["weighted_direction"]) + odds(bank["round_role"]) - odds(bank["round"])
            )
            bank["shift_alive"] = expit(
                odds(bank["weighted_direction"]) + odds(bank["round"]) - odds(bank["round_sequence"])
            )
        saved["mass_" + key] = j
        saved["law_" + key] = m
        saved["risk_" + key] = down
    # Attach the adjusted tactical term to the previous 15s forecast.
    for k in ("round", "round_first", "round_role", "round_sequence", "root_sqrt", "transfer_old", "transfer_smooth"):
        bank["attach_" + k] = expit(base + shift + strength * (odds(bank[k]) - direct - shift))
    delta = odds(bank["round"]) - odds(bank["clock_natural"])
    bank["offset"] = expit(odds(bank["weighted_direction"]) + delta - shift)
    bank["partial"] = expit(odds(bank["weighted_direction"]) + 0.5 * (delta - shift))
    bank["blend"] = (bank["round"] + bank["weighted_direction"]) / 2
    assert all(np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1 for p in bank.values())
    np.savez(path(split), r=r, valid=valid, **records, **saved, **{"win_" + k: p for k, p in bank.items()})


def score():
    d = development()[0]
    rows = []
    for split in SPLITS:
        with np.load(path(split)) as f:
            r = f["r"]
            ok = f["valid"]
            bank = {k: f[k] for k in f if not k.startswith(("mass_", "law_", "risk_"))}
        frame = d.iloc[r]
        first = ~frame.duplicated(["series", "demo", "round"]).to_numpy()
        for task in (
            "time",
            "pair",
            "sequence",
            "trade",
            "fall",
            "survive",
            "conditional",
            "repeat",
            "returnkill",
            "win",
        ):
            raw = {k[len(task) + 1 :]: v for k, v in bank.items() if k.startswith(task + "_")}
            ids = ok if task == "conditional" else r >= 0
            y = frame.win.to_numpy()
            loss = {k: (p - y) ** 2 for k, p in raw.items()} if task == "win" else raw
            pairs = [("clock", k) for k in ("round", "root", "draw")]
            if task == "win":
                pairs = [("weighted_direction", k) for k in raw if k != "weighted_direction"]
                pairs += [
                    (k, "round")
                    for k in (
                        "clock_natural",
                        "clock",
                        "round_natural",
                        "round_first",
                        "round_sequence",
                        "weighted_state",
                        "round_role",
                        "transfer_old",
                    )
                ]
                pairs += [
                    ("round_wrong", "round_role"),
                    ("clock_natural", "round_natural"),
                    ("transfer_old", "identity_old"),
                ]
            elif task != "conditional":
                pairs += [("round", k) for k in ("transfer_old", "transfer_rate", "transfer_smooth")]
                if split == "strict":
                    pairs += [(k, "round") for k in CHECKS if k != "solo" or task in ("pair", "time")]
            scopes = dict(round=ids, clock=ids)
            if task in ("pair", "sequence", "win"):
                scopes.update(first=first, opening=frame.seconds.to_numpy() <= 30, late=frame.seconds.to_numpy() >= 80)
            for scope, m in scopes.items():
                subset = frame.iloc[m]
                use = m[ids]
                w = weights(subset) if scope != "clock" else np.full(len(subset), 1 / len(subset))
                tests = pairs
                if scope != "round":
                    if task == "win":
                        tests = [
                            (a, b)
                            for a, b in tests
                            if b
                            in (
                                "round",
                                "weighted_direction",
                                "round_role",
                                "transfer_old",
                                "offset",
                                "shift_alive",
                                "shift_role",
                                "both200",
                                "focal_round",
                            )
                            and a in ("weighted_direction", "clock_natural", "weighted_state", "round_sequence")
                        ]
                    else:
                        tests = tests[:3]
                diff = np.stack([loss[a][use] - loss[b][use] for a, b in tests], 1)
                ci = intervals(subset, w, diff)
                for j, (a, b) in enumerate(tests):
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            scope=scope,
                            ref=a,
                            model=b,
                            n=len(subset),
                            base=w @ loss[a][use],
                            score=w @ loss[b][use],
                            gain=w @ diff[:, j],
                            **{k: v[j] for k, v in ci.items()},
                        )
                    )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "keelvalue.csv", index=False, float_format="%.10f")
    print(
        frame.query("split=='strict' and scope=='round' and (task=='win' or model=='round')")
        .iloc[:, :13]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS)
    p.add_argument("--score", action="store_true")
    arg = p.parse_args()
    if not arg.score:
        for key in [arg.split] if arg.split else SPLITS:
            build(key)
    if not arg.split:
        score()
