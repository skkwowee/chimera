"""Retrospective live attacker-victim links after opposing damage.

Contrast torso rays at the two latest frames. Separate damage before
movement from damage during that same interval. Geometry is static,
crossing endpoint positions includes crouch changes. Five-second outcomes
stop at round end and do not identify the effect of an escape.
"""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    np.testing.assert_array_equal(d.win[:n], dev.win)
    live = h[:n, -1, :, 5] > 0
    contact = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -4:]
    r, a, b = np.where(contact.any(1) & live[:, :, None] & live[:, None, :])
    assert (a // 5 != b // 5).all()
    age = contact[r, ::-1, a, b].argmax(1)
    rays = np.load(OUT / "covermotion-local.npy", mmap_mode="r")[r, a, b]
    static = np.load(OUT / "sightpast-local.npy", mmap_mode="r")[r, -2:, a, b]
    np.testing.assert_array_equal(static[:, :, 0], rays.diagonal(axis1=1, axis2=2))
    before = rays[:, 0, 0]
    after = rays[:, 1, 1]
    source = ~rays[:, 1, 0]
    target = ~rays[:, 0, 1]
    lost = before & ~after
    view = np.load(OUT / "pastview-local.npz")["possible"][r, -2:, a, b]
    data = np.load(OUT / "outcomes-local.npz")
    repeat = data["damage"][r, a, b]
    reverse = data["damage"][r, b, a]
    death = data["when"][r, b]
    killer = data["who"][r, b]
    hp = h[r, -1, b, 5]
    rows = []
    for group, mask in [
        ("all", r >= 0),
        ("during", age == 0),
        ("prior", age >= 1),
        ("prior_half", age == 1),
        ("older", age >= 2),
        ("prior_low_hp", (age >= 1) & (hp <= 50)),
        ("prior_high_hp", (age >= 1) & (hp > 50)),
        ("prior_seen", (age >= 1) & view[:, 0]),
    ]:
        for status, eligible in [
            ("open", before & after),
            ("closed", lost),
            ("blocked", ~before & ~after),
            ("opened", ~before & after),
            ("target", lost & target & ~source),
            ("source", lost & source & ~target),
            ("either", lost & source & target),
            ("joint", lost & ~source & ~target),
            ("open_seen", before & after & view[:, 1]),
            ("open_unseen", before & after & ~view[:, 1]),
            ("closed_all_rays", lost & ~static[:, 1].any(1)),
        ]:
            m = mask & eligible
            if not m.any():
                continue
            rows.append(
                dict(
                    group=group,
                    status=status,
                    pairs=m.sum(),
                    windows=np.unique(r[m]).size,
                    series=dev.series.iloc[r[m]].nunique(),
                    hp=hp[m].mean(),
                    seen=view[m, 1].sum(),
                    rehit=(repeat[m] > 0).sum(),
                    rehit1=((repeat[m] > 0) & (repeat[m] <= 64)).sum(),
                    retaliate=(reverse[m] > 0).sum(),
                    dead=(death[m] > 0).sum(),
                    dead1=((death[m] > 0) & (death[m] <= 64)).sum(),
                    same_killer=((death[m] > 0) & (killer[m] == a[m])).sum(),
                    victim_wins=(dev.win.to_numpy()[r[m]] == (b[m] < 5)).sum(),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "escapeevents.csv", index=False)
    print(out[out.group.isin(["all", "prior"])].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
