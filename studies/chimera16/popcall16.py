"""One spectator camera call per round per threshold, made at detonation.

Choose a single player to damage any opponent with a fresh flash report.
All five throw-side players compete with no unique response. A wrong
player, tied first edge, or no hit in 2 s counts as a false call.
"""

import numpy as np
import pandas as pd
from gapdouble16 import setup
from history16 import OUT, development


def main():
    d = development()[0]
    rows = []
    with np.load(OUT / "popfire-targets-local.npz") as z:
        source = dict(z)
    for split in ("maps", "teams", "extra"):
        with np.load(OUT / f"popfire-{split}-local.npz") as z:
            sel, r, tick, actual, delay, p = [z[k] for k in ("sel", "r", "tick", "actor", "reply", "full")]
        np.testing.assert_array_equal(
            [r, tick, actual, delay], [source[k][sel] for k in ("r", "tick", "helper", "reply")]
        )
        np.testing.assert_allclose(p.sum(1), 1)
        assert (p >= 0).all()
        np.testing.assert_array_equal(np.lexsort((tick, r)), np.arange(len(r)))
        who = source["who"][sel]
        choice = p[:, :5].argmax(1) + who // 5 * 5
        top = p[:, :5].max(1)
        right = actual == choice
        fire = source["emit"][sel, choice, 0]
        quiet = ~source["prior"][sel, choice, 0].astype(bool)
        won = d.win.to_numpy(int)[r] == (who < 5)
        for name, subset in (("all", np.ones(len(r), bool)), ("quiet", quiet)):
            for cutoff in (0, 0.1, 0.25, 0.5, 0.75):
                options = np.flatnonzero((top >= cutoff) & subset)
                ix = options[np.unique(r[options], return_index=True)[1]]
                if not len(ix):
                    continue
                good = ix[right[ix]]
                margin = setup(d, r[ix])(right[ix] - top[ix])
                rows.append(
                    dict(
                        split=split,
                        scope=name,
                        cutoff=cutoff,
                        rounds=len(np.unique(r)),
                        calls=len(ix),
                        correct=len(good),
                        false=len(ix) - len(good),
                        rate=right[ix].mean(),
                        prob=top[ix].mean(),
                        low=margin["low"],
                        high=margin["high"],
                        wrong_actor=((actual[ix] >= 0) & ~right[ix]).sum(),
                        no_unique=(actual[ix] < 0).sum(),
                        delay=np.median(delay[good]) / 64 if len(good) else np.nan,
                        half=(delay[good] >= 32).sum(),
                        second=(delay[good] >= 64).sum(),
                        before_shot=((fire[good] >= 32) & (fire[good] <= delay[good])).sum(),
                        thrower=(who[ix] == choice[ix]).sum(),
                        won_correct=won[good].sum(),
                        won_false=won[ix[~right[ix]]].sum(),
                    )
                )
                if name == "all" and split == "maps" and cutoff == 0.5:
                    for j in ix[:14]:
                        rec = d.iloc[r[j]]

                        def tag(s):
                            return ("T" if s < 5 else "CT") + str(s % 5 + 1) if s >= 0 else "-"

                        print(
                            rec.demo,
                            rec["round"],
                            tick[j],
                            tag(who[j]),
                            tag(choice[j]),
                            round(top[j], 3),
                            tag(actual[j]),
                            tag(source["target"][sel[j]]),
                            delay[j],
                            fire[j],
                            won[j],
                        )
    report = pd.DataFrame(rows)
    report.round(7).to_csv(OUT / "popcall.csv", index=False)
    print(report.query("scope=='all' and split=='maps'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
