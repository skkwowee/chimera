"""Attribute first damage Brier differences to windows and eligible directed edges.

Rotated and assigned were refit separately. Deltas in windows with no
changed covariates reflect global coefficient changes. Series indices use
development order. Contributions retain original weights, including slices.
"""

import numpy as np
import pandas as pd
from convert16 import weights
from firstrike16 import I, J, labels
from history16 import OUT, development, load_forecasts
from perception16 import channels
from social16 import peer_index


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    h = development()[1]
    live = h[:, -1, :, 5] > 0
    valid = live[:, I] & live[:, J]
    target = labels(valid, 320)[:n]
    info = channels(h, True)
    flash = np.load(OUT / "pastview-local.npz")["flash"][:n]
    clear = flash[:, -1] <= 0
    regained = clear & (flash[:, -3:-1] > 0).any(1)
    smoke = np.load(OUT / "smokeage-local.npz")
    single = smoke["count"][:n, I, J] == 1
    late = single & info["available"][:n, -1, I, J] & clear[:, I] & (smoke["age"][:n, I, J] >= 18 * 64)
    recent = info["clear"][:n, -1, I, J] & regained[:, I]
    assert not (recent & late).any()
    active = late | recent
    assert not (active & ~valid[:n]).any()
    multiple = peer_index(live[:n])[:, I] != I
    changed = active & multiple
    rev = J * 5 + I % 5
    affected = active | active[:, rev]
    series = pd.factorize(dev.series)[0]
    w = weights(dev)
    both = late.any(1) & recent.any(1)
    groups = dict(
        all=np.ones(n, bool),
        unaffected=~active.any(1),
        late_only=late.any(1) & ~both,
        flash_only=recent.any(1) & ~both,
        both=both,
    )
    np.testing.assert_array_equal(sum(list(groups.values())[1:]), np.ones(n))
    rows = []
    ref = pd.read_csv(OUT / "fadehit.csv")
    for split in ("teams", "maps"):
        q = np.load(OUT / f"fadehit-{split}-local.npz")
        loss = {name: (q[name] - target) ** 2 for name in ("late", "rotated", "assigned")}
        delta = loss["rotated"] - loss["assigned"]
        total = delta.sum(1)
        np.testing.assert_allclose(
            w @ total,
            ref[(ref.split == split) & (ref.task == "damage") & (ref.control == "rotated")].gain.item(),
            atol=1e-10,
        )

        def record(name, m, scope, split=split, loss=loss, total=total, delta=delta):
            if not m.any():
                return
            weight = w * m
            by = np.bincount(series, weights=weight * total)
            rows.append(
                dict(
                    split=split,
                    group=name,
                    scope=scope,
                    windows=m.sum(),
                    series=np.unique(series[m]).size,
                    positive=(by > 0).sum(),
                    mass=weight.sum(),
                    directed=active[m].sum(),
                    rotatable=changed[m].sum(),
                    hits=target[m, :50][affected[m]].sum(),
                    late=weight @ loss["late"].sum(1) / weight.sum(),
                    rotated=weight @ loss["rotated"].sum(1) / weight.sum(),
                    assigned=weight @ loss["assigned"].sum(1) / weight.sum(),
                    contribution=weight @ total,
                    eligible=weight @ (delta[:, :50] * affected).sum(1),
                    other=weight @ (delta[:, :50] * ~affected).sum(1),
                    no_hit=weight @ delta[:, -1],
                )
            )

        for name, m in groups.items():
            record(name, m, "all")
            for s in np.unique(series):
                record(name, m & (series == s), f"series_{s + 1:02d}")
            if name != "unaffected":
                record(name, m & (active.sum(1) == 1), "one_link")
                record(name, m & (active.sum(1) > 1), "multi_link")
                record(name, m & (active.sum(1) > 1) & (affected.sum(1) == 2), "reciprocal_only")
                record(name, m & (affected.sum(1) > 2), "multi_pair")
                record(name, m & active.any(1) & ~changed.any(1), "singleton_team")
                record(name, m & changed.any(1), "rotatable")
    out = pd.DataFrame(rows)
    np.testing.assert_allclose(out.contribution, out.eligible + out.other + out.no_hit, atol=1e-10)
    out.to_csv(OUT / "fadeslices.csv", index=False)
    print(out[~out.scope.str.startswith("series_")].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
