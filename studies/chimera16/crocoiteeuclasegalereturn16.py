"""Return within 64 ticks, then follow the next gun death for 64 ticks."""

import numpy as np
import pandas as pd
from crocoiteeuclaseagatecover16 import rotate
from crocoiteeuclaseagatemask16 import ANCHOR, NET, OUT, SPLITS, load
from crocoiteeuclaseindigocal16 import order
from crocoiteeuclasemicatrade16 import phi, solve
from crocoiteeuclaseopalscore16 import score
from crocoitefeedscore16 import first, units

FILE = OUT / "crocoiteeuclasegalereturn-local.npz"


def response(rate, killer):
    n = len(rate)
    ix = np.arange(n)
    attacker = (1 - killer // 5)[:, None] * 5 + np.arange(5)
    v = rate.astype(float)
    incoming = v.sum(2)
    outgoing = v.reshape(n, 2, 5, 5, 4).sum(2)[:, ::-1].reshape(n, 10, 4)
    total = incoming.sum(1)
    after = (total - (incoming + outgoing)[ix, killer]).clip(0)
    after[after < 1e-13] = 0
    rate2 = incoming[ix[:, None], attacker] - v[ix[:, None], attacker, killer[:, None] % 5]
    share = np.divide(rate2, after[:, None], out=np.zeros_like(rate2), where=after[:, None] > 0)
    first_mass = np.zeros((n, 5))
    reply = np.zeros_like(first_mass)
    for h in range(2):
        # A return at fractional time u exposes the responder for 1-u, 1, u bins.
        a, b, c = after[:, h : h + 3].T
        lam = total[:, h]

        def kernel(x, a=a):
            return np.exp(-np.minimum(x, a)) * phi(np.abs(x - a))

        edge = v[ix, killer, :, h] * np.exp(-total[:, :h].sum(1))[:, None]
        # Integrate the probability of the next kill in each piece.
        parts = np.stack(
            [phi(lam) - kernel(lam), kernel(lam) * (-np.expm1(-b)), np.exp(-b) * (kernel(lam) - kernel(lam + c))], 1
        )
        assert parts.min() > -1e-10
        reply += edge * np.einsum("ij,ikj->ik", parts, share[:, :, h : h + 3])
        first_mass += edge * phi(lam)[:, None]
    assert np.all(reply >= -1e-10) and np.all(reply <= first_mass + 1e-10)
    assert (reply.sum(1) <= solve(rate)[:, -1, 0] + 1e-9).all()
    return np.stack([first_mass, first_mass - reply, reply], 2).clip(0, 1)


def actual(b):
    victims, gun, times, valid, tie = order(b)
    k = b["killer"]
    ok = (times[:, 0] <= 64) & (victims[:, 0] == k)
    named = ok[:, None] & (gun[:, :1] % 5 == np.arange(5))
    counter = named & valid[:, None] & ((times[:, 1] - times[:, 0]) <= 64)[:, None] & (victims[:, 1:2] == gun[:, :1])
    return np.stack([named, named & ~counter, counter], 2), tie, times


def main():
    b, z, d, plan = load()
    k = b["killer"]
    y, tie, times = actual(b)
    t = z["t"][b["s"]]
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    groups = units(dict(r=ids), r, dict(untied=~tie))
    actor = (1 - k // 5)[:, None] * 5 + np.arange(5)
    idx = np.arange(len(k))[:, None]
    live = b["alive"][idx, actor]
    wrong = rotate(b["alive"])[idx, actor] % 5
    rows = []
    calls = []
    out = {}
    print("ties", tie.sum(), "events", y[~tie].sum((0, 1)))
    with np.load(NET) as f, np.load(ANCHOR) as a:
        for split in SPLITS:
            rate = f[split + "_instant_rate"]
            p = response(rate, k)
            assert not p[~live].any()
            assert not y[~live].any()
            probs = dict(
                instant=p,
                pad=response(a[split + "_pad_rate"], k),
                slow=response(f[split + "_forward_rate"], k),
                reverse=response(rate[..., ::-1], k),
                flat=response(np.repeat(rate.mean(3, keepdims=True), 4, axis=3), k),
                wrong=p[idx, wrong],
                uniform=live[:, :, None] * p.sum(1, keepdims=True) / live.sum(1)[:, None, None],
            )
            val = {}
            for name, q in probs.items():
                out[split + "_" + name] = q
                val[name] = np.c_[((y - q) ** 2).sum(1), (y.sum(1) - q.sum(1)) ** 2]
                if name not in ("instant", "pad"):
                    continue
                for j, target in enumerate(("first", "holds", "counter")):
                    risk = q[:, :, j].max(1)
                    who = q[:, :, j].argmax(1)
                    for cut in [0.03, 0.05, 0.1, 0.2] if j == 2 else [0.2, 0.35, 0.5, 0.65]:
                        call = first(r, t, risk >= cut, risk)
                        use = call[~tie[call]]
                        if not len(use):
                            continue
                        hits = use[y[use, who[use], j]]
                        miss = use[~y[use, who[use], j]]
                        counter = y[use, who[use], 2]
                        lag = times[hits, int(j == 2)]
                        calls.append(
                            dict(
                                split=split,
                                model=name,
                                target=target,
                                cut=cut,
                                rounds=len(ids),
                                calls=len(call),
                                tied=len(call) - len(use),
                                forecast=risk[use].mean(),
                                hits=len(hits),
                                false=len(miss),
                                named_first=y[use, who[use], 0].sum(),
                                counter=counter.sum(),
                                lead_ms=np.median(lag) * 1000 / 64 if len(hits) else np.nan,
                            )
                        )
                        if split == "strict" and name == "instant" and j == 1 and cut == 0.35:
                            for h in [hits[0], use[counter][0] if counter.any() else miss[0]]:
                                print(ids[r[h]], t[h], k[h], actor[h, who[h]], p[h, who[h]], times[h, :2], y[h, who[h]])
            score(
                rows,
                d,
                groups,
                split,
                "return",
                val,
                ["first", "holds", "counter", "any_first", "any_holds", "any_counter"],
                "instant",
            )
            print(split)
    np.savez(FILE, **out)
    for key, table in [("return", rows), ("calls", calls)]:
        pd.DataFrame(table).to_csv(OUT / ("crocoiteeuclasegale" + key + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
