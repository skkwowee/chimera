"""Petedunnite. How long is the first wound warning useful?

Reuse Esseneite's earliest qualifying wound per round. Freeze
that selection before simulating review delay. Recheck only the
killer's survival, remaining enemies and round end at each step.
Same source and additional hits are retrospective diagnostics.
Use all initial cases in the denominator for lost positive alerts.
Development spectators only. No evidence of perception.
"""

import numpy as np
import pandas as pd
from esseneiteview16 import OUT, cases, first, load, outcomes, window


def main():
    d, z = load()
    t = cases(z, 0)
    y = outcomes(d, z, t)
    r, i, tick = t["r"], t["i"], t["tick"]
    a, e = window(z["raw"], r, tick, 96)
    _, at, s, v, g, k, p = e.T
    ok = (v == i[a]) & (s >= 0) & (s // 5 != v // 5) & (g == 1) & (k == 0) & (p > 0)
    wound = np.full(len(i), 999)
    np.minimum.at(wound, a[ok], at[ok] - tick[a[ok]])
    same = ok & (at == tick[a] + wound[a]) & (s == z["by"][r[a], i[a]])
    source = np.zeros(len(i), bool)
    source[a[same]] = True
    again = np.full(len(i), 999)
    next_ = ok & (at > tick[a] + wound[a])
    np.minimum.at(again, a[next_], at[next_] - tick[a[next_]])

    def active(time):
        enemy = np.arange(10) // 5 != i[:, None] // 5
        return (z["fall"][r, i] > time) & (z["end"][r] > time) & ((z["fall"][r] > time[:, None]) & enemy).any(1)

    rows = []
    for name, scope in (("all", r >= 0), ("trade", t["trade"])):
        for cap in (8, 16, 32, 64):
            start = tick + wound
            idx = first(r, start, tick, scope & active(start) & (wound <= cap))
            positive = y["counter"][idx].sum()
            if name == "trade" and cap == 16:
                assert (len(idx), positive) == (35, 31)
            for step in (0, 4, 8, 16, 24, 32):
                calls = idx[active(start + step)[idx]]
                hits = calls[y["counter"][calls]]
                lead = (t["loss"][hits] - wound[hits] - step) / 64
                assert (lead > 0).all()
                rows.append(
                    dict(
                        scope=name,
                        cap=cap,
                        wait=step,
                        rounds=len(np.unique(r[scope])),
                        original=len(idx),
                        calls=len(calls),
                        hits=len(hits),
                        miss=len(calls) - len(hits),
                        lost=positive - len(hits),
                        same=source[hits].sum(),
                        rate=len(hits) / max(1, len(calls)),
                        lead=np.median(lead) if len(lead) else np.nan,
                        usable=(lead >= 0.25).sum(),
                        repeat=(again[calls] <= wound[calls] + step).sum(),
                        wins=y["win"][calls].sum(),
                    )
                )
                if name == "trade" and cap == 16 and step == 0:
                    for flag in (True, False):
                        j = calls[y["counter"][calls] == flag][0]
                        rec = d.iloc[r[j]]
                        print(
                            rec.pair, rec["map"], rec["round"], start[j], i[j], flag, t["loss"][j] - wound[j], source[j]
                        )
    df = pd.DataFrame(rows)
    print(df[df.cap == 16].to_string(index=False))
    df.to_csv(OUT / "petedunniteaudit.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
