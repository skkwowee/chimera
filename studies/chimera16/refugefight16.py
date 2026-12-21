"""After a fresh injury, do they trade damage or come back into line?

Use fixed two-second windows from each prediction time. Include the
final tick of the round. A death or finish without the event is a miss.
Reappearance uses the sampled geometry only, so damage can lead it.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from refugegrid16 import read
from refugeline16 import lines, owner


def risk(z, f, cut):
    for key in ["r", "off", "tick"]:
        np.testing.assert_array_equal(z[key], f[key])
    k = np.flatnonzero(z["off"] == cut)[0]
    state = owner(f, k)
    ix = np.flatnonzero(state >= 0)
    gap = z["off"] - cut
    later = (gap > 0) & (gap <= 128)
    contact = np.where((f["forward"] > 0) & later, gap, 999).min(1)
    ev = np.load(OUT / "popfire-local.npz")["events"]
    r, t, i, j, g, e, v = ev.T
    h = ev[(e == 0) & (g == 1) & (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (v > 0)]
    h = h[np.lexsort((h[:, 1], h[:, 0]))]

    def lags(u):
        r = z["r"][u]
        a, b = np.searchsorted(h[:, 0], [r, r + 1])
        x = h[a:b]
        i, j = z["i"][u], z["j"][u]
        dt = x[:, 1] - z["tick"][u] - cut
        mask = (dt > 0) & (dt <= min(128, z["remaining"][u] - cut))

        def first(p, q):
            return int(np.min(dt[mask & p & q], initial=999))

        return [first(x[:, 2] == p, x[:, 3] == q) for p, q in [(i, j), (j, i)]] + [
            first(x[:, 2] != i, x[:, 3] == j),
            first(x[:, 2] != j, x[:, 3] == i),
        ]

    repeat, reply, other, helped = np.array([lags(u) for u in ix]).T
    return dict(
        ix=ix, k=k, state=state[ix], repeat=repeat, reply=reply, other=other, helped=helped, contact=contact[ix]
    )


def main():
    z = read()
    f = lines()
    d = development()[0]
    rows = []
    for cut in [16, 32, 64]:
        t = risk(z, f, cut)
        ix = t["ix"]
        r = z["r"][ix]
        win = d.win.to_numpy()[r] == (z["j"][ix] < 5)
        a, b, c = (t[k] for k in ["repeat", "reply", "contact"])
        for group, name in enumerate(["clear", "either", "victim", "shooter", "joint", "blocked", "all"]):
            m = t["state"] == group if group < 5 else t["state"] > 0 if group == 5 else t["state"] >= 0
            hit = m & (a <= 128)
            rows.append(
                dict(
                    cut=cut,
                    group=name,
                    n=m.sum(),
                    rounds=len(np.unique(r[m])),
                    repeat=hit.sum(),
                    reply=(b[m] <= 128).sum(),
                    repeat_first=(a[m] < b[m]).sum(),
                    reply_first=(b[m] < a[m]).sum(),
                    ties=((a[m] == b[m]) & (b[m] <= 128)).sum(),
                    other=(t["other"][m] <= 128).sum(),
                    helped=(t["helped"][m] <= 128).sum(),
                    contact=(c[m] <= 128).sum(),
                    repeat_before_sample=(a[hit] < c[hit]).sum(),
                    repeat_no_sample=(c[hit] > 128).sum(),
                    victim_wins=win[m].sum(),
                    win_share=win[m].mean(),
                    repeat_rate=hit.sum() / m.sum(),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "refugefight.csv", index=False)
    print(table.query("cut==32").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
