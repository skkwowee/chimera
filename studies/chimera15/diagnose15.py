"""Standalone transfer gaps and within-team action onset discrimination."""

import numpy as np
import pandas as pd
from actions15 import GRID
from compare15 import data
from sequence15 import EPOCHS
from swing15 import DEST, weights
from transfer15 import SETTINGS


def transfer():
    frame, y, _, valid = data()
    ref = pd.read_csv(DEST / "transfer.csv").set_index("recipe")
    rows = []
    for model, (frames, attention) in SETTINGS.items():
        a = np.load(DEST / f"rep-{frames}-{int(attention)}-1.npy")[:, EPOCHS.index(12)]
        b = np.load(DEST / f"transfer-{model}.npy")
        assert a.shape == b.shape == (3, len(valid))
        base = (a.mean(0)[valid] - y) ** 2
        stress = (b.mean(0)[valid] - y) ** 2
        for name in ["all", *sorted(frame["map"].unique())]:
            sel = np.ones(len(y), bool) if name == "all" else frame["map"].eq(name).to_numpy()
            w = weights(frame[sel])
            if name == "all":
                np.testing.assert_allclose(w @ stress, ref.loc[model, "brier"])
            rows.append(
                dict(
                    model=model,
                    map=name,
                    windows=int(sel.sum()),
                    series=frame[sel].series.nunique(),
                    team=w @ base[sel],
                    team_map=w @ stress[sel],
                    increase=w @ (stress - base)[sel],
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "transfer_gap.csv", index=False)
    print(table.query("map=='all'").round(6).to_string(index=False))


def onset():
    from features14 import ROOT
    from player_pool14 import score
    from within_team14 import concordance

    frame, _, _, valid = data()
    h = np.load(ROOT / "history.npy", mmap_mode="r")[valid, -1]
    labels = np.load(ROOT / "behavior.npy")[valid]
    rows = []
    for name, (scale, _start, end) in GRID.items():
        if not scale or end < 5:
            continue
        pred = np.load(DEST / f"players-{name}.npy")[valid]
        for action, j, channel, threshold in [("walk", 4, 10, 0), ("crouch", 3, 11, 0.5)]:
            active = h[:, :, channel] > threshold
            for group, mask in [("inactive", ~active), ("active", active)]:
                y = np.where(mask, labels[:, :, j], -1)
                p = pred[:, :, j]
                count, _ = concordance(p, y)
                scores = score(frame, y, p)
                rows.append(
                    dict(
                        model=name,
                        action=action,
                        current=group,
                        windows=int((count > 0).sum()),
                        pairs=int(count.sum()),
                        concordance=scores.con.mean(),
                        above_chance=int((scores.con > 0.5).sum()),
                        brier=scores.brier.mean(),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "onset.csv", index=False)
    print(table.round(5).to_string(index=False))


if __name__ == "__main__":
    transfer()
    onset()
