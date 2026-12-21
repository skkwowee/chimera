"""Online diagnostics for replay form after earlier rounds of the same map.

At each round start update anonymous players from five-second opening
kills and whether the killer stayed alive, less what the held spectator
forecast predicted. Compute a team-only control, a rotation of all five histories per team
and a score from earlier round results. Compare residuals accumulated
only while each player was alive to their time-weighted team mean.
These are online histories. No change to the single-pause benchmark.
All updates reset by demo and explicitly exclude the ongoing round.
Only fully completed rounds can inform a new forecast. No retraining.

Use an exploratory fixed precision of 12 as in reefform. Use a living
team contrast on round log odds and a player difference for the
conditional T shooter on the true pair as a separate diagnostic.
All comparisons are development only. No causal attribution.
"""

import numpy as np
import pandas as pd
from focalprice16 import parts
from gapfresh16 import rotate
from history16 import OUT, development
from jettyscore16 import archive
from keelnet16 import DEATH, SPLITS, I, J, path
from keelpay16 import sample
from order16 import weights
from reefform16 import past
from reefgrid16 import read as roster
from scipy.special import expit, logit
from tidetail16 import intervals


def report(frame, split, scope, task, mask, prob, y):
    sub = frame.iloc[mask]
    w = weights(sub) if task == "win" and scope != "clock" else np.full(len(sub), 1 / len(sub))
    loss = {k: (v[mask] - y[mask]) ** 2 for k, v in prob.items()}
    checks = [("prior", k) for k in prob if k != "prior"] + [("wrong", "survival"), ("team", "survival")]
    if task == "win":
        checks.append(("updated", "updated_history"))
    diff = np.stack([loss[a] - loss[b] for a, b in checks], 1)
    ci = intervals(sub, w, diff)
    return [
        dict(
            split=split,
            scope=scope,
            task=task,
            ref=a,
            model=b,
            n=len(sub),
            base=w @ loss[a],
            score=w @ loss[b],
            gain=w @ diff[:, j],
            **{k: v[j] for k, v in ci.items()},
        )
        for j, (a, b) in enumerate(checks)
    ]


def main():
    d = development()[0]
    z, code, _ = sample(d)
    slots = roster()
    groups = d.groupby(["series", "demo"]).ngroup().to_numpy()
    direction = np.eye(10)[I] - np.eye(10)[J]
    team = np.where(np.arange(10) < 5, 1.0, -1.0)
    rows = []
    for split in SPLITS:
        with np.load(path(split, "clock")) as f:
            r = f["r"]
            joint = f["detail"].astype(float).sum(1)
        frame = d.iloc[r].reset_index(drop=True)
        ix = np.searchsorted(z["r"], r)
        np.testing.assert_array_equal(z["r"][np.isin(groups[z["r"]], groups[r])], r)
        with np.load(archive(split)) as f:
            np.testing.assert_array_equal(r, f["r"])
            _, _, who = parts(f["law_smooth"])
        with np.load(OUT / f"jettyearly-{split}-win-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            prior = f["weighted_direction"]
        live = z["valid"][ix].reshape(-1, 10, 5).any(2)
        first = ~frame.duplicated(["series", "demo", "round"]).to_numpy()
        group = frame.groupby(["series", "demo", "round"])
        mass = 1 / group.series.transform("size").to_numpy()
        y = frame.win.to_numpy()
        event = z["pos"][ix, 0]
        target = np.eye(51)[event, :50]
        alive = (code[ix] > 0) & ~DEATH[(code[ix] - 1) % 7]
        signed = (target - joint.sum(2)) @ direction
        intact = (target * alive[:, None] - joint[:, :, ~DEATH].sum(2)) @ direction
        score = target @ abs(direction)
        start = ((y - prior) * first)[:, None] * team
        active = ((y - prior) * mass)[:, None] * live * team
        mean = ((y - prior) * mass)[:, None] * team
        seen = mass[:, None] * live
        x = np.stack([signed, intact, score, start, active, mean, seen, np.broadcast_to(first[:, None], live.shape)], 2)
        history = past(frame, slots[r], x)
        assert not history[frame["round"].to_numpy() == 1].any()
        # Changing the current final round cannot affect any prior.
        end = frame["round"].to_numpy() == frame.groupby(["series", "demo"])["round"].transform("max").to_numpy()
        np.testing.assert_array_equal(history, past(frame, slots[r], x * (~end)[:, None, None]))
        kills, safe, n, open_, played, all_, time, rounds = history.transpose(2, 0, 1)

        def avg(v):
            return v.reshape(-1, 2, 5).mean(2).repeat(5, axis=1)

        skill = safe / (12 + 0.25 * n)
        base = played / (12 + 0.25 * time)
        values = dict(
            survival=skill,
            kills=kills / (12 + 0.25 * n),
            death=(kills - safe) / (12 + 0.25 * n),
            team=avg(skill),
            wrong=np.take_along_axis(skill, rotate(np.ones_like(live)), axis=1),
            personal=skill - avg(skill),
            opening=0.5 * open_ / (12 + 0.25 * rounds),
            active=0.5 * base,
            relative=base - avg(base),
            outcome=0.5 * all_ / (12 + 0.25 * rounds),
            joint=0.5 * (base + skill),
        )
        eligible = event < 50
        pair = np.where(event < 25, event, 5 * (event % 5) + event // 5 - 5).clip(0, 24)
        rule = who[np.arange(len(r)), pair]
        contrast = live * team / live.reshape(-1, 2, 5).sum(2).repeat(5, 1)
        win = {"prior": prior}
        duel = {"prior": rule}
        for k, v in values.items():
            win[k] = expit(logit(prior) + (contrast * v).sum(1))
            gap = v[np.arange(len(r)), I[pair]] - v[np.arange(len(r)), J[pair]]
            duel[k] = expit(logit(rule.clip(1e-10, 1 - 1e-10)) + gap)
        with np.load(OUT / f"keelearly-{split}-win-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            win["updated"] = f["close_graft"]
        win["updated_history"] = expit(logit(win["updated"]) + (contrast * values["outcome"]).sum(1))
        for scope, mask in dict(
            all=r >= 0, first=first, clock=r >= 0, second_half=frame["round"].to_numpy() > 12
        ).items():
            rows.extend(report(frame, split, scope, "win", mask, win, y))
        rows.extend(report(frame, split, "clock", "duel", eligible, duel, event < 25))
    df = pd.DataFrame(rows)
    print(df.query("split=='strict' and scope=='all'").iloc[:, :13].round(7).to_string(index=False))
    df.to_csv(OUT / "keelform.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
