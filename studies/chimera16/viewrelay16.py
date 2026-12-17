"""Does a new sight link follow another teammate losing the same opponent?"""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    np.testing.assert_array_equal(dev.win, d.win[:n])
    seen = np.load(OUT / "pastview-local.npz")["possible"][:n]
    prev = seen[:, -2]
    now = seen[:, -1]
    live = h[:n, -1, :, 5] > 0
    side = np.arange(10) // 5
    r, c, a = np.where(now & ~prev & (side[:, None] != side))
    assert (live[r, c] & live[r, a]).all()
    teammate = (side == c[:, None] // 5) & (np.arange(10) != c[:, None])
    before = teammate & prev[r, :, a]
    lost = before & ~now[r, :, a]
    active = live[r]
    same = (before & now[r, :, a]).any(1)
    prior = before.any(1)
    alive_loss = (lost & active).any(1)
    death_loss = (lost & ~active).any(1)
    cases = np.select(
        [same, alive_loss & death_loss, alive_loss, death_loss],
        ["retained", "mixed", "live_loss", "death_loss"],
        default="none",
    )
    np.testing.assert_array_equal(cases == "none", ~prior)
    damage = np.load(OUT / "outcomes-local.npz")
    t = damage["damage"][r, c, a]
    when = damage["when"][r, c]
    reply = (t > 0) & (t <= 64)
    direct = reply & ((when == 0) | (when >= t))
    contact = np.load(DEST / "contact_local.npy", mmap_mode="r")[r, -1]
    index = np.arange(len(r))
    clean = ~(contact[index, c, a] | contact[index, a, c]).astype(bool)
    has_ally = (teammate & active).any(1)
    unseen = ~seen[r, :-1, c, a].any(1)
    unchanged = (live[r] == (h[r, -2, :, 5] > 0)).all(1)
    rows = []
    for label, mask in (
        ("all", r >= 0),
        ("ally", has_ally),
        ("stable", has_ally & unchanged),
        ("no_contact", has_ally & unchanged & clean),
        ("new_4s", has_ally & unchanged & clean & unseen),
    ):
        for case in np.unique(cases):
            use = (cases == case) & mask
            if not use.any():
                continue
            rows.append(
                dict(
                    subset=label,
                    prior=case,
                    links=use.sum(),
                    windows=np.unique(r[use]).size,
                    series=dev.series.iloc[r[use]].nunique(),
                    hits=reply[use].sum(),
                    live_hits=direct[use].sum(),
                    rate=direct[use].mean(),
                    earlier_contact=(~clean[use]).sum(),
                )
            )
    frame = pd.DataFrame(rows)
    assert frame[frame.subset == "all"].links.sum() == len(r)
    print(frame.round(4).to_string(index=False))
    frame.to_csv(Path(__file__).parent / "development" / "viewrelay.csv", index=False)


if __name__ == "__main__":
    main()
