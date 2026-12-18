"""Which living CT first damages the actual future collector?

Within the same five-second forecast horizon, the labels give only the
first damage tick per directed pair. Later repeats by the same CT are
unobserved. Conditioning on successful pickup excludes failed approaches.
Sight at cutoff uses a torso at the dropper's origin, not the C4 entity.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from social16 import peer_index


def main():
    dev = load_forecasts()[0]
    _, h, _, _ = development()
    z = pd.read_pickle(OUT / "groundclock-local.pkl").reset_index(drop=True)
    wait = np.load(OUT / "groundwait-local.npy")
    g = np.load(OUT / "groundguard-local.npz")
    np.testing.assert_array_equal(g["ix"], z.row)
    mask = (z.row.to_numpy() < len(dev)) & (wait > 0) & (wait <= 320)
    event = z[mask].reset_index(drop=True)
    wait = wait[mask]
    r = event.row.to_numpy()
    frame = dev.iloc[r]
    names = (frame.series.astype(str) + "_" + frame.demo).to_numpy()
    lookup = {}
    for name in np.unique(names):
        data = np.load(OUT / "forkdrops_local" / (name + ".npy"))
        for k, t, _, death, lag, picker, _, _ in data:
            if lag > 0:
                lookup[name, k, t] = (lag, picker, death)
    now = frame.seconds.to_numpy() * 64
    drop = now - np.rint(64 * event.age.to_numpy()).astype(int)
    keys = list(zip(names, frame["round"].to_numpy(), drop, strict=True))
    assert len(keys) == len(set(keys))
    lag, picker, death = np.array([lookup[key] for key in keys]).T
    np.testing.assert_array_equal(death, event.death)
    np.testing.assert_array_equal(drop + lag, now + wait)
    assert ((picker >= 0) & (picker < 5) & (h[r, -1, picker, 5] > 0)).all()
    live = h[r, -1, :, 5] > 0
    peer = peer_index(live)[:, 5:] - 5
    live = live[:, 5:]
    damage = np.load(OUT / "outcomes-local.npz")["damage"][r, 5:, picker]
    same = damage == wait[:, None]
    before = (damage > 0) & (damage < wait[:, None])
    after = damage > wait[:, None]
    sight = g["sight"][mask, -1, 5:]
    now_view = sight[:, :, 1] & live
    held = now_view & g["sight"][mask, 0, 5:, 1] & (event.age.to_numpy()[:, None] >= 1)
    kind, ammo, reload = np.load(OUT / "readystate-local.npy")[r, -1, 5:].transpose(2, 0, 1)
    ready = (kind >= 4) & (ammo > 0) & (reload == 0)
    dist = g["route"][mask, -1, 5:]
    nearest = dist == np.where(live, dist, np.inf).min(1, keepdims=True)
    actual = np.load(OUT / "pastview-local.npz")["possible"][r, -1, 5:, picker]
    features = dict(
        guard=now_view,
        armed=ready & now_view,
        held=held,
        crouched=(h[r, -1, 5:, 11] >= 0.5) & now_view,
        upright=(h[r, -1, 5:, 11] < 0.5) & now_view,
        wall=sight[:, :, 0],
        turn=sight[:, :, 2],
        peer=np.take_along_axis(now_view, peer, 1),
        nearest=nearest,
        collector=actual,
        guard_no_collector=now_view & ~actual,
    )
    rows = []
    for scope, flag in dict(
        all=np.ones(len(r), bool),
        death=death == 1,
        other=death == 0,
        choice=live.sum(1) > 1,
        balanced=(wait >= 64) & (wait <= 256),
        no_prior=~(before | same).any(1),
    ).items():
        for period, target, at_risk in [("before", before, live), ("after", after, live & ~before & ~same)]:
            use = at_risk & flag[:, None]
            hit = target & use
            for model, x in features.items():
                watch = x & use
                alt = ~x & use
                mixed = watch.any(1) & alt.any(1)
                count = hit.sum(1)
                expected = count * watch.sum(1) / use.sum(1).clip(min=1)
                rows.append(
                    dict(
                        scope=scope,
                        period=period,
                        model=model,
                        pickups=flag.sum(),
                        hit_pickups=hit.any(1).sum(),
                        dead_at_cut=(target & ~live & flag[:, None]).sum(),
                        same_tick=(same & flag[:, None]).sum(),
                        hits=hit.sum(),
                        pairs=use.sum(),
                        covered=watch.sum(),
                        assigned=(hit & watch).sum(),
                        expected=expected.sum(),
                        other_hits=(hit & alt).sum(),
                        other_pairs=alt.sum(),
                        mixed=mixed.sum(),
                        mixed_hits=count[mixed].sum(),
                        mixed_assigned=(hit & watch)[mixed].sum(),
                        mixed_expected=expected[mixed].sum(),
                        hit_series=len(np.unique(frame.series.to_numpy()[hit.any(1)])),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "groundthreat.csv", index=False)
    print(out[(out.scope == "all") | ((out.model == "guard") & (out.scope != "all"))].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
