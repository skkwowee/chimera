"""Can a previously blocked opponent pick up the reference killer? Development only."""

import numpy as np
import pandas as pd
from gapliveview16 import flash_estimate
from scipy.special import expit
from startcover16 import clouds, obscured
from worldbroad16 import OUT, compare, fit
from worldinertia16 import OFF
from worldproject16 import project
from worldreadiness16 import main as run
from worldturngate16 import read


def main():
    rows = []
    calls = []

    def study(d, r, t, old, now, u, s, v, aim, active, access, opener, idx, variants, fire, recent, trade, lead):
        n = len(r)
        ref = v == opener[u]
        a, b, c = u[ref], s[ref], v[ref]

        def group(z):
            return np.bincount(a, z, minlength=n)

        future = read(d, t, 3)
        rays = project(d, r, old, now, future, a, b, c, separate=True)
        raw = np.concatenate(
            [t["x"][:, :, :, 14], np.stack([read(d, t, 1)[:, :, 14], now[:, :, 14], future[:, :, 14]], 1)], axis=1
        )
        ready = flash_estimate(raw, -np.r_[OFF, 8, 16, 32])[:, -1] < 0.1
        eye = future[:, :, :3].copy()
        eye[:, :, 2] += 64 - 18 * future[:, :, 11]
        body = future[:, :, :3].copy()
        body[:, :, 2] += 45 - 14 * future[:, :, 11]
        fog = obscured(
            clouds(d.iloc[r].reset_index(drop=True).assign(seconds=t["clock"] + 0.5)), a, eye[a, b], body[a, c]
        )
        alive = (future[a, b, 5] > 0) & (future[a, c, 5] > 0)
        seen = access[ref]
        line = alive & rays[:, 4] & ~fog & ready[a, b]
        exposed = group(seen) > 0
        loss = (group(seen & alive) > 0) & (group(seen & alive & rays[:, 4]) == 0)
        switch = loss & (group(line & ~seen) > 0)
        keys = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
        with np.load(OUT / "popfire-local.npz") as f:
            log = f["events"]
        stamps = np.full((n, 10), 999)
        for k, key in enumerate(keys):
            lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
            _, stamp, src, dst, gun, kind, dmg = log[lo:hi].T
            delta = stamp - t["tick"][k]
            ok = (
                (delta > 32)
                & (delta <= 128)
                & (dst == opener[k])
                & (src >= 0)
                & (src // 5 != dst // 5)
                & (gun == 1)
                & (kind == 0)
                & (dmg > 0)
            )
            np.minimum.at(stamps[k], src[ok], delta[ok])
        at = stamps[a, b]
        first = (at == stamps.min(1)[a]) & (at < 999)
        valid = group(first) <= 1
        first &= valid[a]
        blocked = ~seen
        q = np.flatnonzero(blocked)
        h = a[q]

        def total(z):
            return np.bincount(h, z, minlength=n)

        y = first[q]
        open32 = line[q]
        survived = alive[q]
        near = np.exp(-np.linalg.norm(now[a, b, :3] - now[a, c, :3], axis=1) / 650)
        shooter = idx[a, b]
        killer = idx[a, c]
        focus = aim[ref]
        neutral = np.c_[
            np.ones(len(a)),
            near,
            focus,
            rays[:, 0],
            active[ref],
            now[a, b, 5] / 100,
            now[a, c, 5] / 100,
            recent[shooter] < 16,
            recent[killer] < 16,
            group(seen)[a],
            group(seen * focus)[a],
            group(seen * near)[a],
        ]

        def design(k):
            clear = rays[:, k] & active[ref]
            return np.c_[neutral, clear, clear * focus, group(clear & seen)[a]][q]

        designs = {
            "static": neutral[q],
            "both": design(1),
            "peer": design(3),
            "back": design(2),
            "observer": design(5),
            "killer": design(6),
        }

        def score(split, meta, g, use, w, fold, *args):
            test = use & valid & (total(np.ones(len(q))) > 0)
            assert not (use[h] & y & ~survived).any()
            losses = {}
            for name, x in designs.items():

                def binary(z, mask, x=x):
                    ids = np.flatnonzero(mask)
                    beta = fit(x[ids], z[ids], np.arange(len(ids)), w[:, h[ids]], True, pen=32)
                    return expit((x * beta[fold[h]]).sum(1))

                live = binary(survived, np.ones(len(q), bool))
                opening = live * binary(open32, survived)
                direct = binary(y, valid[h])
                mix = opening * binary(y, valid[h] & open32) + (live - opening) * binary(
                    y, valid[h] & survived & ~open32
                )
                losses[name] = np.c_[total((opening - open32) ** 2), total((direct - y) ** 2), total((mix - y) ** 2)]
                for tag, risk in [("direct", direct), ("mix", mix)]:
                    peak = np.zeros(n)
                    np.maximum.at(peak, h, risk)
                    pick = np.full(n, len(q))
                    np.minimum.at(pick, h, np.where(risk == peak[h], np.arange(len(q)), len(q)))
                    for cutoff in [0.05, 0.1, 0.2]:
                        flag = use & (peak >= cutoff)
                        chosen = pick[flag]
                        ok = chosen[y[chosen]]
                        times = (at[q[ok]] - 16) / 64
                        calls.append(
                            dict(
                                split=split,
                                model=name,
                                head=tag,
                                threshold=cutoff,
                                reads=use.sum(),
                                exposed=(use & exposed).sum(),
                                lost=(use & loss).sum(),
                                switch=(use & switch).sum(),
                                switch_hits=(use[h] & switch[h] & y & open32).sum(),
                                ties=(use & ~valid).sum(),
                                pairs=use[h].sum(),
                                openings=(use[h] & open32).sum(),
                                events=(use[h] & y).sum(),
                                opened_hits=(use[h] & open32 & y).sum(),
                                calls=len(chosen),
                                expected=risk[chosen].sum(),
                                hits=len(ok),
                                errors=len(chosen) - len(ok),
                                median_s=np.median(times) if len(ok) else np.nan,
                                half_s=(times >= 0.5).sum(),
                            )
                        )
            tests = [("both", k) for k in designs if k != "both"]
            for name, mask in [("all", test), ("exposed", test & exposed)]:
                compare(rows, meta, g, mask, 16, name, split, losses, tests, ["access", "direct", "mix"])
                compare(
                    rows,
                    meta,
                    g,
                    mask,
                    16,
                    name,
                    split,
                    {"mix": losses["both"][:, 2:], "direct": losses["both"][:, 1:2]},
                    [("mix", "direct")],
                    ["damage"],
                )
            print(split, test.sum(), flush=True)

        return score

    run(disengage=study)
    pd.DataFrame(rows).to_csv(OUT / "worldhandoff16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldhandoff16_calls.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
