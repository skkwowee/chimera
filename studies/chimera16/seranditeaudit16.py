"""Serandite. Both sides lose a player vs an actual reply.
First warning per eligible development round. A reply requires another
ally killing the first victim's enemy killer strictly later within the
original two-second window. Slot order resolves simultaneous first
deaths. Keep replay examples in local stdout only.
"""

import numpy as np
import pandas as pd
from johannseniteaudit16 import slot
from seranditescore16 import FILE, development, e, m, outcomes, read, sequence


def replies(z, first):
    with np.load(m.OUT / "popfire-local.npz") as f:
        r, t, a, v, _, kind, _ = f["events"].T
    ok = (kind == 1) & (v >= 0)
    keys = (100 * r[ok].astype(np.int64) + v[ok]) * 10**7 + t[ok]
    order = np.argsort(keys)
    keys = keys[order]
    assert (np.diff(keys) > 0).all()
    attacker = a[ok][order]
    row = np.arange(len(first))

    def lookup(victim):
        dt = z["die"][row, victim]
        q = (100 * z["r"].astype(np.int64) + victim) * 10**7 + z["t"] + dt
        i = np.searchsorted(keys, q).clip(max=len(keys) - 1)
        return np.where(q == keys[i], attacker[i], -1), dt

    victim = (first - 1).clip(min=0)
    killer, lead = lookup(victim)
    answer, end = lookup(killer.clip(min=0))
    trade = (
        (first > 0)
        & (killer >= 0)
        & (killer // 5 != victim // 5)
        & (answer >= 0)
        & (answer // 5 == victim // 5)
        & (answer != victim)
        & (lead < end)
        & (end <= 128)
    )
    return victim, killer, answer, lead, end, trade


def main():
    z, _, arms = read(FILE)
    d = development()[0]
    first, dead = outcomes(z, 128)
    victim, killer, answer, lead, end, trade = replies(z, first)
    both = dead[:, :5].any(1) & dead[:, 5:].any(1)
    assert not (trade & ~both).any()
    ally = np.arange(10) // 5 == z["u"][:, None] // 5
    rows = []
    for split in ("strict", "teams", "maps"):
        score = sequence(arms[split + "_128"], ally)[2]
        for cut in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
            i = e.first_crossing(z, score, cut)
            hits = i[both[i]]
            replies_idx = i[trade[i]]
            rows.append(
                dict(
                    split=split,
                    cut=cut,
                    eligible=len(np.unique(z["r"])),
                    calls=len(i),
                    hits=len(hits),
                    false=len(i) - len(hits),
                    forecast=score[i].mean(),
                    observed=both[i].mean(),
                    trades=len(replies_idx),
                    first_s=np.median(lead[hits]) / 64,
                    reply_s=np.median(end[replies_idx]) / 64,
                    early=(lead[hits] >= 16).sum(),
                )
            )
            if split == "strict" and cut == 0.3:
                for cases in (replies_idx, i[both[i] & ~trade[i]], i[~both[i]]):
                    if not len(cases):
                        continue
                    j = cases[score[cases].argmax()]
                    rec = d.iloc[z["r"][j]]
                    print(
                        rec.pair,
                        rec["map"],
                        rec["round"],
                        z["t"][j],
                        slot(z["u"][j]),
                        score[j],
                        both[j],
                        trade[j],
                        (slot(killer[j]), slot(victim[j]), lead[j]) if first[j] and killer[j] >= 0 else "-",
                        (slot(answer[j]), end[j]) if trade[j] else "-",
                        np.where(dead[j], z["die"][j], 0),
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "seranditeaudit.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
