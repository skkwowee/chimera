"""Offline CT timing prompts on development replay windows.

Assumed 40s fuse, 5s with kit or 10s without. Plant elapsed is a replay
timestamp, not knowledge of a visible countdown. No planted coordinates,
teammate or opponent state. Own alive/not-already-defusing flags determine
applicability. Own 1s displacement >=100 units distinguishes movement.
The CT bomb-zone bit was uninformative, so no site proximity is assumed.
No travel estimate or instruction to blindly commit. Suppress prompts
when clock, kit or rules are uncertain. Step size between forecasts is 5s.
The next 5s of own defusing flags and eventual team win are labels only.
Taps can be fakes. CT win need not involve this player. No causal inference.
"""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def prompt(elapsed, kit, moving, fuse=40):
    """Return replay advice and raw time before nominal latest start."""
    if fuse != 40 or kit not in (True, False) or elapsed is None or not 0 <= elapsed < fuse:
        return None, None
    budget = fuse - elapsed - (5 if kit else 10)
    if budget <= 0:
        return "Do not count on finishing a fresh defuse with your current equipment.", budget
    if budget <= 5:
        where = "Budget for travel." if moving else "Check whether you can reach the bomb in time."
        return f"{where} A fresh defuse needs {5 if kit else 10}s. At most five seconds of margin remain.", budget
    if budget <= 10:
        return "Check your route and reserve time for a full defuse.", budget
    return None, budget


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    own = h[:, -1, 5:]
    planted = own[:, :, 13] > 0
    ongoing = np.load(DEST / "observed_local.npy", mmap_mode="r")[:, -1, 5:, 3] > 0
    elapsed = np.load(DEST / "clock_local.npy", mmap_mode="r")[:, 0]
    kit = np.load(OUT / "kits-local.npy", mmap_mode="r")[:, -1, 5:]
    movement = np.linalg.norm(own[:, :, :2] - h[:, -3, 5:, :2], axis=2)
    eligible = planted & (own[:, :, 5] > 0) & ~ongoing
    valid = (elapsed[:, None] >= 0) & (elapsed[:, None] < 40) & np.isin(kit, [0, 1])
    r, i = np.where(eligible & valid)
    print(
        "eligible, suppressed, fuse elapsed",
        eligible.sum(),
        (eligible & ~valid).sum(),
        (eligible & (elapsed[:, None] >= 40)).sum(),
    )
    k = kit[r, i].astype(bool)
    on = movement[r, i] >= 100
    budget = np.array([prompt(float(t), bool(b), bool(p))[1] for t, b, p in zip(elapsed[r], k, on, strict=True)])
    assert prompt(None, False, True) == (None, None) and prompt(30, None, False) == (None, None)
    assert prompt(35, True, True)[1] == 0 and prompt(29, False, False)[1] == 1
    band = np.select([budget <= 0, budget <= 5, budget <= 10], ["expired", "urgent", "prepare"], default="earlier")
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    keys = pd.DataFrame(dict(rd=rounds, player=i, band=band, t=d.seconds.to_numpy()[r]))
    select = keys.t == keys.groupby(["rd", "player", "band"]).t.transform("min")
    # Future labels only. First observed defusing flag is not a completion.
    flags = np.load(OUT / "defuseticks-local.npy", mmap_mode="r")[r, :, i]
    begin = np.where(flags.any(1), (flags.argmax(1) + 1) / 64, np.nan)
    ctwin = d.win.to_numpy()[r] == 0
    rows = []
    for name, subset in [("pooled", r >= 0), ("scored", r < n), ("extra", r >= n)]:
        for label in np.unique(band):
            for group, mask in [("all", r >= 0), ("kit", k), ("no_kit", ~k), ("moving", on), ("low_displacement", ~on)]:
                m = select.to_numpy() & subset & (band == label) & mask
                if not m.any():
                    continue
                tap = m & np.isfinite(begin)
                rows.append(
                    dict(
                        split=name,
                        band=label,
                        group=group,
                        player_rounds=m.sum(),
                        rounds=np.unique(rounds[m]).size,
                        median_budget=np.median(budget[m]),
                        starts=tap.sum(),
                        starts_before_deadline=(tap & (begin < budget)).sum(),
                        median_lead_to_start=np.median(begin[tap]) if tap.any() else np.nan,
                        ct_wins=ctwin[m].sum(),
                        ct_win_rate=ctwin[m].mean(),
                        starts_with_ct_win=(tap & ctwin).sum(),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "coachclock.csv", index=False, float_format="%.5f")
    print(df[(df.split == "pooled") | (df.group == "all")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
