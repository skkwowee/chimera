"""First rapid trade call in a round. Forecasts use spectator
geometry. Separate the time to the opening duel and the actual reply."""

import numpy as np
import pandas as pd
from crocoiteberylrank16 import FILE as RANK
from crocoiteberylrank16 import edges
from crocoiteberylscore16 import FILE, NET, OUT, PEEK, candidates, development, sample
from crocoiteberylwhich16 import branches, reverse


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(PEEK) as b, np.load(NET) as net, np.load(RANK) as ranks:
        s = b["s"]
        for other in (f["s"], net["s"], ranks["s"]):
            np.testing.assert_array_equal(s, other)
        ids, r = np.unique(z["r"][s], return_inverse=True)
        tick = z["t"][s] + 32
        i, e, ok, slot = [ranks[k] for k in ("i", "e", "ok", "slot")]
        p, w = edges()
        rapid = b["branch"] == 1
        first = b["firstedge"]
        actual = w[first.clip(max=49)] // 5 * 5 + slot
        onset = b["lag"]
        reply = b["nxt"]
        assert ((reply[rapid] - onset[rapid]) <= 96).all()
        for split in ("strict", "teams", "maps"):
            edge, mass = branches(candidates(f, b, net, split)["hybrid"])
            transfer = reverse(edge, i, e, ok)
            ranked = (ranks[split + "_project"] + transfer) / 2
            law = np.zeros((len(s), 50, 5))
            law[i, e] = ranked * mass[i, e, None]
            # Shared branch head can put mass on a reply by an eliminated team.
            # Fold that impossible branch into no rapid return.
            allowed = np.zeros_like(mass, bool)
            allowed[i, e] = ok.any(1)
            print(split, (mass * (~allowed)).sum() / len(s))
            np.testing.assert_allclose(law.sum((1, 2)), (mass * allowed).sum(1), atol=1e-6)
            actor = law.reshape(len(s), 2, 5, 5, 5).sum((2, 3))[:, ::-1].reshape(len(s), 10)
            who = actor.argmax(1)
            chain = law.reshape(len(s), -1).argmax(1)
            for name, prob, hit in (
                ("any", actor.sum(1), rapid),
                ("who", actor.max(1), rapid & (actual == who)),
                ("chain", law.max((1, 2)), rapid & (chain == first * 5 + slot)),
            ):
                for cut in (0.04, 0.08, 0.12, 0.16, 0.2, 0.25):
                    j = np.flatnonzero(prob >= cut)
                    if not len(j):
                        continue
                    j = j[np.lexsort((tick[j], r[j]))]
                    group = j[np.unique(r[j], return_index=True)[1]]
                    hits = group[hit[group]]
                    miss = group[~hit[group]]
                    if not len(hits):
                        continue
                    rows.append(
                        dict(
                            split=split,
                            endpoint=name,
                            cut=cut,
                            n=len(group),
                            hits=len(hits),
                            possible=len(ids),
                            expected=prob[group].mean(),
                            observed=len(hits) / len(group),
                            firstlead=np.median(onset[hits]),
                            lead=np.median(reply[hits]),
                            early=(onset[hits] > 32).sum(),
                            other=rapid[miss].sum(),
                        )
                    )
                    if split == "strict" and name == "chain" and cut == 0.08:
                        for sel in (hits, miss):
                            for j in sel[:3]:
                                a = chain[j] // 5
                                print(
                                    d.iloc[ids[r[j]]][["demo", "round"]].tolist(),
                                    tick[j],
                                    p[a],
                                    w[a],
                                    5 * (w[a] // 5) + chain[j] % 5,
                                    prob[j],
                                    hit[j],
                                    onset[j],
                                    reply[j],
                                    first[j],
                                    b["branch"][j],
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteberylreview.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
