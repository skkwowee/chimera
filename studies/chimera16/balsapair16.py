"""Balsa. Which opponent gets the first kill, holding Edge victim risk fixed?

Strict held development forecasts only. Report First5 and All as in
Balsascore. For each possible victim, keep the original total probability
of that victim across both time bins, as well as no death and unknown.
Edge retains its inferred opposing author. Uniform divides mass equally
over living opponents. Duel gives all mass to the other participant of
the index injury when that participant is alive, else uses Uniform. Aim
weights living opponents by exp(-3D eye-to-torso error in degrees / 10).
Rotate replaces each live attacker's mass by the next living teammate's
mass in cyclic slot order. A sole opponent is unchanged. No new fitting.

Pair scores sum squared errors over all 52 classes. Positive gain favors
Edge. Initial and outside contributions split the improvement by forecast
columns, not by the future result. Top ranks only the 50 actual links,
not the no-death label. Top_outside keeps clocks whose best link lies
outside both directions of the index duel. Alternative forces the best
non-index link whenever one has positive mass. These two measures have
different denominators. Rank ties use canonical slot order. Unknown
authors and no death count as misses. Intervals resample series at fixed
predictions. Estimates describe possible fights, not perception or intent.
"""

import numpy as np
import pandas as pd
from balsabank16 import BANK
from balsascore16 import actual, read, scopes
from history16 import OUT, development
from rotateroute16 import bootstrap


def alternatives(t):
    held = read(t, "strict", "edge")
    n = len(t["r"])
    pair = held["pair"]
    links = pair[:, :50].reshape(n, 10, 5)
    mass = links.sum(2, keepdims=True)
    np.testing.assert_allclose(mass[:, :, 0], held["start"][:, :20].reshape(n, 10, 2).sum(2), atol=1.0e-6)
    live = t["live"]
    opp = np.repeat(live.reshape(n, 2, 5)[:, ::-1], 5, 1)
    assert not links[~opp].any()
    assert not mass[~live].any()
    # Balsabank orders victims by injured side, preserving the relative
    # five-slot order of each opposing side. Both orientations retained.
    src = np.arange(5)[None, None, :]
    dst = t["sort"][:, :, None]
    index = ((dst == t["j"][:, None, None]) & (src == t["i"][:, None, None] % 5)) | (
        (dst == t["i"][:, None, None]) & (src == t["j"][:, None, None] % 5)
    )
    assert (index.sum((1, 2)) == 2).all()
    np.testing.assert_array_equal(index, t["edge"][..., 13:15].any(-1))
    uniform = opp / opp.sum(2, keepdims=True)
    direct = index & opp
    duel = np.where(direct.any(2, keepdims=True), direct, uniform)
    # Balsabank relation channel 5 is the shooter's angle to this victim.
    aim = t["edge"][..., 5].astype(float) * opp
    aim /= aim.sum(2, keepdims=True)
    # Cycle to the next live slot in each opposing team, wrapping around.
    target = (src[..., None] + np.arange(1, 6)) % 5
    valid = np.take_along_axis(opp[:, :, :, None], target, axis=2)
    next_slot = (src + 1 + valid.argmax(3)) % 5
    rotated = np.take_along_axis(links, next_slot, axis=2) * opp
    np.testing.assert_array_equal(rotated[opp.sum(2) == 1], links[opp.sum(2) == 1])
    bank = dict(edge=pair)
    for key, v in dict(uniform=mass * uniform, duel=mass * duel, aim=mass * aim, rotate=rotated).items():
        np.testing.assert_allclose(v.sum(2, keepdims=True), mass, atol=1.0e-12)
        assert not v[~opp].any()
        bank[key] = np.c_[v.reshape(n, 50), pair[:, 50:]]
    return bank, index.reshape(n, 50)


def main():
    with np.load(BANK) as f:
        t = dict(f)
    d = development()[0]
    r = t["r"]
    y = actual(t)["pair"]
    bank, index = alternatives(t)
    errors = {k: (p - y) ** 2 for k, p in bank.items()}
    table = []
    choices = scopes(t)
    for name in ("first5", "all"):
        ix = choices[name]
        boot = bootstrap(d, r[ix])
        info = dict(split="strict", scope=name, clocks=len(ix), rounds=len(np.unique(r[ix])))
        for ref, v in errors.items():
            if ref == "edge":
                continue
            e = errors["edge"]
            diff = (v - e)[ix]
            delta = diff.sum(1)
            inside = (diff[:, :50] * index[ix]).sum(1)
            outside = (diff[:, :50] * ~index[ix]).sum(1)
            np.testing.assert_allclose(inside + outside, delta, atol=1.0e-12)
            table.append(
                dict(
                    **info,
                    task="pair",
                    ref=ref,
                    model="edge",
                    n=len(ix),
                    base=v[ix].sum(1).mean(),
                    score=e[ix].sum(1).mean(),
                    initial=inside.mean(),
                    outside=outside.mean(),
                    **boot(delta),
                )
            )
        for key, full in bank.items():
            p = full[ix, :50]
            peak = p.argmax(1)
            other = np.where(index[ix], -1.0, p)
            alternate = other.argmax(1)
            available = other.max(1) > 0
            selected = ~index[ix, peak]
            for task, pick, mask in (
                ("top", peak, np.ones(len(ix), bool)),
                ("top_outside", peak, selected),
                ("alternative", alternate, available),
            ):
                if not mask.any():
                    continue
                subset = ix[mask]
                target = pick[mask]
                correct = y[subset, target]
                lag = t["delay"][subset]
                pred = full[subset, target]
                assert (pred > 0).all()
                ci = bootstrap(d, r[subset])(correct)
                table.append(
                    dict(
                        **info,
                        task=task,
                        model=key,
                        n=len(subset),
                        hits=int(correct.sum()),
                        rate=correct.mean(),
                        forecast=pred.mean(),
                        no_death=int(y[subset, 50].sum()),
                        unknown=int(y[subset, 51].sum()),
                        other_hits=int((y[subset, :50] * (~index[subset])).sum()),
                        half=int(correct @ (lag >= 32)),
                        second=int(correct @ (lag >= 64)),
                        tied=int(((full[subset, :50] == pred[:, None]).sum(1) > 1).sum()),
                        low=ci["low"],
                        high=ci["high"],
                        series=ci["series"],
                    )
                )
    pd.DataFrame(table).to_csv(OUT / "balsapair.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
