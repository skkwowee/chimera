"""Top cached helper versus nearest living ally for sampled firearm injuries.
First selects earliest sampled event before restricting candidates or fire,
ties by victim slot. First_victim selects earliest per victim and round.
Nearest uses pre-impact XYZ age 1..8 ticks. Ready uses last strictly prior
coarse sample 1..32 ticks back, firearm-like item, ammo positive, no reload.
This does not guarantee ability to fire. Prior covers any ally weapon_fire
in ticks -32..-1. Clean also excludes prior return hits and same-tick events.
Replies require firearm damage against this shooter in ticks +1..32.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from impacthelper16 import candidates


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, j, idx, k, _, hit, lag, _ = candidates(d, h)
    use = r[idx] < n
    r, j = r[r < n], j[r < n]
    idx, k, hit, lag = [v[use] for v in (idx, k, hit, lag)]
    z = np.load(OUT / "retaliate-local.npz")
    age = z["event"][r, j, 0]
    ans = z["answer"][r, j]
    slots = np.arange(10)
    ally = (slots // 5 == j[:, None] // 5) & (slots != j[:, None])
    prior = (ally & (ans[:, :, 3] > 0)).any(1)
    clean = ~(ally & (ans[:, :, 3:5].any(2) | ans[:, :, 6:].any(2))).any(1)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    t = d.seconds.to_numpy()[r] * 64 - age

    def earliest(group):
        order = np.lexsort((j, t, group))
        return np.isin(np.arange(len(r)), order[np.unique(group[order], return_index=True)[1]])

    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")[r, 15 - age // 8]
    gap = np.linalg.norm(pose[idx, k, :3] - pose[idx, j[idx], :3], axis=1)
    item, ammo, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r[idx], 3 - age[idx] // 32, k].T
    ready = (item >= 4) & (ammo > 0) & (reload == 0)
    count = np.bincount(idx, minlength=len(r))
    nready = np.bincount(idx[ready], minlength=len(r))
    responses = np.bincount(idx[hit], minlength=len(r))
    assert responses.max() == 1

    def pick(score):
        order = np.lexsort((k, -score, idx))
        out = np.full(len(r), -1)
        out[idx[order[np.unique(idx[order], return_index=True)[1]]]] = order[
            np.unique(idx[order], return_index=True)[1]
        ]
        return out

    near = pick(-gap)
    near_ready = pick(np.where(ready, -gap, -np.inf))
    rows = []
    for split in ["teams", "maps"]:
        cache = np.load(OUT / f"impacthelper-{split}-local.npz")
        for key, v in dict(r=r[idx], j=j[idx], k=k).items():
            np.testing.assert_array_equal(cache[key], v)
        p = cache["full"]
        full = pick(p)
        for scope, sel in dict(all=r >= 0, first=earliest(rd), first_victim=earliest(rd * 10 + j)).items():
            for name, mask in dict(
                available=count >= 1,
                choice=count >= 2,
                no_prior=~prior,
                clean=clean,
                clean_choice=clean & (count >= 2),
                two_ready=nready >= 2,
                clean_two_ready=clean & (nready >= 2),
                all_ready=(nready == count) & (count >= 2),
                clean_all_ready=clean & (nready == count) & (count >= 2),
                top_ready=ready[full],
                top_unready=~ready[full],
                disagree=full != near,
                confident=p[full] >= 0.20,
            ).items():
                m = sel & mask & (count >= 1)
                a, b = full[m], near[m]
                c = np.where(nready[m] > 0, near_ready[m], b)
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        group=name,
                        events=sel.sum(),
                        calls=m.sum(),
                        rounds=np.unique(rd[m]).size,
                        responses=responses[m].sum(),
                        full=hit[a].sum(),
                        nearest=hit[b].sum(),
                        nearest_ready_fallback=hit[c].sum(),
                        full_only=(hit[a] & ~hit[b]).sum(),
                        near_only=(hit[b] & ~hit[a]).sum(),
                        full_after16=(lag[a] > 16).sum(),
                        near_after16=(lag[b] > 16).sum(),
                        top_ready=ready[a].sum(),
                        nearest_ready=ready[b].sum(),
                        full_rate=hit[a].mean(),
                        nearest_rate=hit[b].mean(),
                        forecast=p[a].mean(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "allypick.csv", index=False)
    print(out.query("scope!='first_victim'").iloc[:, :14].to_string(index=False))


if __name__ == "__main__":
    main()
