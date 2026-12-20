"""Development replay card overlap. Two distinct races over ticks +1..32.
Helper alert predicts any living ally beating the shooter in helper exchanges.
Named hit also requires the top helper. Return predicts surviving victim
damaging shooter before shooter hits victim again. Neither race has priority
over the other. Ties within each race miss. Both can be true. Cross-order
compares successful response ticks only. No combined probability assumed.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    z = dict(np.load(OUT / "allhit-local.npz"))
    tr = np.load(OUT / "alltrain-local.npz")
    for key in ["r", "tick", "i", "j"]:
        np.testing.assert_array_equal(tr[key][: len(z[key])], z[key])
    rows = []
    for split in ["teams", "maps"]:
        sp = np.load(OUT / f"allspace-{split}-local.npz")
        cp = np.load(OUT / f"allcompete-{split}-local.npz")
        ev, keep, k, rev, start = [sp[key] for key in ("ev", "keep", "k", "rev", "start")]
        rd = z["r"][ev]
        series = d.series.to_numpy()[rd]
        alive = np.load(OUT / "allseverity-local.npy")[ev, 0] > 0
        out = z["reply"][ev[rev], k]
        lag = np.minimum.reduceat(out, start)
        loss = np.minimum.reduceat(z["incoming"][ev[rev], k], start)
        back = z["reply"][ev, z["j"][ev]]
        repeat = z["incoming"][ev, z["j"][ev]]
        ally = lag < loss
        returned = back < repeat
        assert keep.sum() == 4434 and (alive & keep).sum() == 3211
        assert not (returned & ~alive).any()
        q = cp["return_first_aim"]
        ret = alive & (q >= 0.4)
        check = (
            pd.read_csv(OUT / "allcompete.csv")
            .query("target=='return_first' and subset=='survived' and model=='aim'")
            .set_index("split")
        )
        assert ((keep & ret).sum(), (keep & ret & returned).sum()) == tuple(check.loc[split, ["calls40", "correct40"]])
        for name in ["allgateextra", "allgate"]:
            g = np.load(OUT / f"{name}-{split}-local.npz")
            for archive in (cp, g):
                np.testing.assert_array_equal(ev, archive["ev"])
                np.testing.assert_array_equal(keep, archive["keep"])
            np.testing.assert_array_equal(rev[g["best"]], np.arange(len(ev)))
            p = g["cal"]
            help_call = p >= 0.2
            named = ally & (lag == out[g["best"]])
            ref = pd.read_csv(OUT / f"{name}.csv").query("model=='cal' and level==.2").set_index("split")
            assert ((keep & help_call).sum(), (keep & help_call & named).sum()) == tuple(
                ref.loc[split, ["calls", "named"]]
            )
            for scope, a in dict(all=keep, survived=keep & alive, lethal=keep & ~alive).items():
                for group, mask in dict(
                    helper=help_call,
                    return_alert=ret,
                    helper_only=help_call & ~ret,
                    return_only=ret & ~help_call,
                    overlap=ret & help_call,
                    either=ret | help_call,
                    no_call=~(ret | help_call),
                ).items():
                    m = a & mask
                    if not m.any():
                        continue
                    both = m & ally & returned
                    success = (named & help_call) | (returned & ret)
                    rows.append(
                        dict(
                            split=split,
                            gate=name,
                            scope=scope,
                            group=group,
                            calls=m.sum(),
                            rounds=np.unique(rd[m]).size,
                            series=np.unique(series[m]).size,
                            ally=ally[m].sum(),
                            named=named[m].sum(),
                            victim=returned[m].sum(),
                            both=both.sum(),
                            both_named=(both & named).sum(),
                            neither=(m & ~ally & ~returned).sum(),
                            helper_tie=(m & (lag == loss) & (lag < 33)).sum(),
                            duel_tie=(m & (back == repeat) & (back < 33)).sum(),
                            helper_earlier=(both & (lag < back)).sum(),
                            victim_earlier=(both & (lag > back)).sum(),
                            cross_tie=(both & (lag == back)).sum(),
                            helper_mean=p[m].mean(),
                            helper_rate=ally[m].mean(),
                            return_mean=q[m].mean() if alive[m].all() else np.nan,
                            return_rate=returned[m].mean(),
                            any_correct=success[m].sum(),
                            any_rate=success[m].mean() if group != "no_call" else np.nan,
                        )
                    )
    out = pd.DataFrame(rows)
    assert (out.both == out.helper_earlier + out.victim_earlier + out.cross_tie).all()
    out.to_csv(OUT / "alljoint.csv", index=False)
    print(out.query("gate=='allgateextra' and scope=='survived'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
