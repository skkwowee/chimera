"""First opposing firearm damage in ticks 1..128 among players alive at cutoff.

Incident clock starts with either direction of HP loss. Role-specific
clocks separately measure first hit dealt and first hit taken. Count a
directed hit as shared if it is earliest for both endpoints (ties allowed).
Ties mean multiple directed pairs, not pellets. Past damage includes
all opposing damage types in the two seconds up to cutoff.
"""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    live = h[:, -1, :, 5] > 0
    gun = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[..., 0]
    valid = (gun > 0) & (gun <= 128)
    assert not (valid & ~(live[:, :, None] & live[:, None, :])).any()
    lag = np.where(valid, gun, 129)
    out = lag.min(2)
    inc = lag.min(1)
    first = np.minimum(out, inc)
    dealt = valid & (lag == first[:, :, None])
    taken = valid & (lag == first[:, None, :])
    share = dealt & taken
    give = valid & (lag == out[:, :, None])
    receive = valid & (lag == inc[:, None, :])
    roles = give & receive
    k = dealt.sum(2) + taken.sum(1)
    tied = k > 1
    paired = share.any(2) | share.any(1)
    strict = share & (k[:, :, None] == 1) & (k[:, None, :] == 1)
    strict_player = strict.any(2) | strict.any(1)
    active = first <= 128
    np.testing.assert_array_equal(active, k > 0)
    assert strict_player.sum() == 2 * strict.sum()
    age = np.load(OUT / "fireclock-local.npz")["age"]
    past = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -4:]
    hurt = past.any((1, 2))
    hit = past.any((1, 3))
    fired = age >= 0
    rows = []
    for split, selection in [
        ("scored", np.arange(len(d)) < n),
        ("extra", np.arange(len(d)) >= n),
        ("all_dev", np.ones(len(d), bool)),
    ]:
        masks = dict(
            all=live,
            T=np.arange(10) < 5,
            CT=np.arange(10) >= 5,
            fired=fired,
            silent=~fired,
            fired_half=fired & (age < 32),
            hurt=hurt,
            dealt=hit,
            quiet=~(fired | hurt | hit),
        )
        for f in (0, 1):
            for a in (0, 1):
                for b in (0, 1):
                    masks[f"fire{f}_hurt{a}_dealt{b}"] = (fired == f) & (hurt == a) & (hit == b)
        for scope, m in masks.items():
            use = live & selection[:, None] & m
            eligible = active & use
            if not use.any():
                continue

            def count(z, use=use):
                return int(z[use].sum())

            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    live=use.sum(),
                    windows=use.any(1).sum(),
                    active=count(active),
                    rate=active[use].mean(),
                    ties=count(tied),
                    tie_fraction=tied[eligible].mean() if eligible.any() else np.nan,
                    both_directions=count(dealt.any(2) & taken.any(1)),
                    first_dealt=count(dealt.any(2)),
                    first_taken=count(taken.any(1)),
                    shared=count(paired),
                    strict_shared=count(strict_player),
                    asymmetric=count(active & ~paired),
                    shared_fraction=paired[eligible].mean() if eligible.any() else np.nan,
                    strict_fraction=strict_player[eligible].mean() if eligible.any() else np.nan,
                    shared_edges_as_shooter=count(share.sum(2)),
                    strict_edges_as_shooter=count(strict.sum(2)),
                    shooter_first_only=count((dealt & ~taken).sum(2)),
                    victim_first_only=count((taken & ~dealt).sum(1)),
                    outgoing=count(out <= 128),
                    incoming=count(inc <= 128),
                    out_ties=count(give.sum(2) > 1),
                    in_ties=count(receive.sum(1) > 1),
                    role_shared_edges_as_shooter=count(roles.sum(2)),
                    role_out_only=count((give & ~receive).sum(2)),
                    role_in_only=count((receive & ~give).sum(1)),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "firstmutual.csv", index=False)
    print(
        table[
            (table.scope == "all")
            | (
                (table.split == "scored")
                & table.scope.isin(["fired", "silent", "hurt", "quiet", "dealt", "fired_half"])
            )
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
