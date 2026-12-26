"""Pre-kill damage and immediate return kills. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from worldbroad16 import OUT, compare, core, development, fit
from worldrefresh16 import main as run
from worldreplysight16 import contacts


def history(row, p, q, tick, after):
    d = development()[0]
    r = core()["r"]
    key = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    recent = np.zeros((len(r), 10, 10, 3), bool)
    for k in np.unique(row):
        lo, hi = np.searchsorted(log[:, 0], [key[k], key[k] + 1])
        _, stamp, s, v, gun, kind, hp = log[lo:hi].T
        age = tick[k] - stamp
        use = (age >= 0) & (age <= 32) & (s >= 0) & (v >= 0) & (gun == 1) & (kind == 0) & (hp > 0)
        recent[k, s[use], v[use], np.searchsorted([0, 8], age[use])] = True
    peer = rotate(after)
    return recent[row, p, q], recent[row, q, p], recent[row, peer[row, p], q]


def main(extension=None, prefix="worldpretrade16", motion=False, matched=None):
    rows = []
    calls = []
    groups = []
    cache = {}

    def study(
        split,
        meta,
        g,
        mask,
        w,
        fold,
        clocks,
        h,
        row,
        p,
        q,
        actor,
        dead,
        after,
        current,
        role,
        designs,
        second,
        lookup,
        tick,
        delta,
        delay,
        trade,
        y,
        context,
        extra,
        target,
        forecast,
    ):
        if not cache:
            cache.update(contacts(row, p, q, tick, delta, current, after, designs))
            cache["history"] = history(row, p, q, tick, after)
        hit, reverse, wrong = cache["history"]
        n = len(g)
        eligible = mask & (delta <= 96)
        weights = w * (delta <= 96)
        left = np.log(np.maximum(97 - delta[row], 1) / 64)
        late = second & (delay[row] >= 0.5)
        early = second & ~late
        obs = np.flatnonzero(second)
        istrade = role[:, 1]

        def total(x):
            return np.bincount(row, x, minlength=n)

        np.testing.assert_array_equal(total(istrade & second), trade)
        fast = total(early & istrade)
        slow = trade - fast
        pre = hit[:, 1:].any(1)
        active = total(pre & istrade) > 0
        same = total(hit[:, 0] & istrade) > 0
        # Use one observed kill per round for descriptive conversion rates.
        cand = np.flatnonzero(eligible)
        seq = cand[np.argsort(tick[cand], kind="stable")]
        _, take = np.unique(g[seq], return_index=True)
        unique = seq[take]
        category = np.where(active, "prior", np.where(same, "same_tick_only", "neither"))
        for name in ["prior", "same_tick_only", "neither"]:
            a = unique[category[unique] == name]
            groups.append(
                dict(
                    split=split,
                    group=name,
                    rounds=len(a),
                    early=fast[a].sum(),
                    late=slow[a].sum(),
                    same_responder=total(istrade & second & pre)[a].sum(),
                    early_same=total(istrade & early & pre)[a].sum(),
                )
            )
        scores = {}
        masses = {}

        def model(z):
            x = np.c_[designs["update"], z]
            co = np.vstack([fit(x, second, h, w[k : k + 5, clocks], True, pen=32) for k in range(0, len(w), 5)])
            a = np.exp((x * co[fold[row]]).sum(1))
            prob = a / (1 + total(a)[row])
            feat = np.c_[np.ones(len(row)), left, role, designs["update"][:, -16:], z]
            beta = fit(feat[obs], late[obs], np.arange(len(obs)), weights[:, row[obs]], True, pen=32)[fold[row]]
            frac = expit((feat * beta).sum(1))
            return prob * (1 - frac), prob * frac

        _, fixed = model(cache["update"])

        def assess(name, z):
            a, b = model(z)
            quick = a * (1 - total(fixed)[row]) / (1 - total(b)[row]).clip(1e-12)
            prob = quick + fixed
            assert (prob >= 0).all() and (total(prob) <= 1 + 1e-7).all()
            risk = total(quick * istrade)
            mass = np.zeros(extra.shape[:2])
            mass[np.arange(n), 1 + dead] = 1 - total(prob)
            np.add.at(mass, (row, lookup[dead[row], q]), prob)
            win = forecast(extra, prob=mass)
            if matched is not None:
                masses[name] = mass
                if name == "move":
                    masses["move_winner"] = win
                    masses["timing"] = (quick, fixed, a + b)
                    masses["shooter"] = p
                    masses["live_hp"] = after * current[:, :, 5]
                    masses["prior_pose"] = (designs["motion"][0], designs["prior"]) if "motion" in designs else None
                    masses["reply_inputs"] = (
                        designs["update"],
                        z,
                        h,
                        clocks,
                        second,
                        late,
                        left,
                        row,
                        role,
                        lookup,
                        q,
                        forecast.training_weights,
                    )
            scores[name] = np.c_[
                total((quick - early) ** 2 + (fixed - late) ** 2) + (total(prob) - total(second)) ** 2,
                (risk - fast) ** 2,
                total(istrade * (quick - early) ** 2) + (risk - fast) ** 2,
                (win - y) ** 2,
            ]
            for frac in [0.05, 0.1, 0.2]:
                peak = pd.Series(risk[eligible]).groupby(g[eligible]).max().sort_values(ascending=False).to_numpy()
                budget = round(len(peak) * frac)
                a = seq[risk[seq] >= peak[budget - 1]]
                _, sel = np.unique(g[a], return_index=True)
                k = a[sel]
                assert len(k) == budget
                good = k[fast[k] > 0]
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        coverage=frac,
                        rounds=len(peak),
                        calls=len(k),
                        hits=len(good),
                        errors=len(k) - len(good),
                        expected=risk[k].sum(),
                        median_s=np.median(delay[good]) if len(good) else np.nan,
                        quarter_s=(delay[good] >= 0.25).sum(),
                        prior=active[k].sum(),
                    )
                )

        flash = cache["flash"]
        assess("flash", flash)
        assess("full", cache["full"])
        if extension is not None:
            tests = extension(
                split, row, p, q, tick, after, designs, istrade, early, second, unique, total, cache, assess
            )
        else:
            for name, z in [
                ("prior", hit[:, 1:]),
                ("swap", wrong[:, 1:]),
                ("incoming", reverse[:, 1:]),
                ("same", hit[:, :1]),
                ("all", hit),
            ]:
                assess(name, np.c_[flash, z, z * istrade[:, None]])
            tests = [("prior", key) for key in scores if key != "prior"] + [("all", "full"), ("all", "same")]
        compare(
            rows,
            meta,
            g,
            eligible,
            16,
            "response",
            split,
            scores,
            tests,
            ["timed_edge", "early_trade", "early_trader", "winner"],
        )
        if matched is not None:
            matched(
                split,
                meta,
                g,
                eligible,
                w,
                fold,
                row,
                p,
                actor,
                dead,
                current,
                after,
                role,
                designs,
                delta,
                y,
                context,
                extra,
                target,
                masses,
                scores,
            )
        print(split, eligible.sum(), flush=True)

    run(study=study, motion=motion)
    for data, suffix in [(rows, ""), (calls, "_calls"), (groups, "_groups")]:
        pd.DataFrame(data).to_csv(OUT / f"{prefix}{suffix}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
