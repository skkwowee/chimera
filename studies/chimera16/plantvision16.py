"""Potential sight of the current C4 carrier and nearest living T teammate.

All features use five snapshots from two seconds before the cutoff through
the cutoff. Roles and both endpoints' survival are frozen at the cutoff.
Prior frames describe those players, regardless of earlier C4 possession.
The cyclic control reassigns both players together among currently live Ts.
With two Ts it exchanges their roles. With one T the carrier is unchanged
and the missing escort block is zero. A sightline does not prove awareness.
"""

import numpy as np
from history16 import OUT, development, load_forecasts
from social16 import peer_index


def cues(d, h, ix):
    """Return team, carrier, escort, actual and wrong designs in input row order."""
    ix = np.asarray(ix)
    assert ix.ndim == 1 and len(d) == len(h)
    assert ((ix >= 0) & (ix < len(h))).all()
    x = h[ix, -1]
    live = x[:, :, 5] > 0
    row = np.arange(len(ix))
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0]
    carrier = inv.argmax(1)
    assert (inv.sum(1) == 1).all() and live[row, carrier].all()
    assert not x[:, 0, 13].any()
    ally = live[:, :5] & (np.arange(5) != carrier[:, None])
    present = ally.any(1)
    gap = np.linalg.norm(x[:, :5, :3] - x[row, carrier, None, :3], axis=2)
    escort = np.where(ally, gap, np.inf).argmin(1)
    escort = np.where(present, escort, carrier)
    peer = peer_index(live)
    other = peer[row, carrier]
    second = peer[row, escort]
    np.testing.assert_array_equal(other != carrier, present)
    np.testing.assert_array_equal(second != escort, present)
    np.testing.assert_array_equal(other != second, present)
    assert live[row, other].all() and live[row, second].all()
    assert (other < 5).all() and (second < 5).all()

    with np.load(OUT / "pastview-local.npz") as data:
        view = data["possible"]
        assert view.shape == (len(d), 9, 10, 10)
        view = view[ix, -5:]
    valid = live[:, None, :5, None] & live[:, None, None, 5:]
    outgoing = view[:, :, :5, 5:] & valid
    incoming = view[:, :, 5:, :5].swapaxes(2, 3) & valid
    summaries = [present]
    personal = []
    for links in (outgoing, incoming):
        # Each mask retains axes (window, T, CT). A recent link can persist
        # across samples but counts at most once per pair in each block.
        for mask in (links[:, -1], links[:, :-1].any(1)):
            summaries.extend([mask.sum((1, 2)) / 5, mask.any(2).sum(1) / 5, mask.any(1).sum(1) / 5])
            personal.extend([mask.any(2), mask.sum(2) / 5])
    team = np.column_stack(summaries)
    player = np.stack(personal, axis=2)
    a = player[row, carrier]
    b = player[row, escort] * present[:, None]
    u = player[row, other]
    v = player[row, second] * present[:, None]
    result = dict(
        team=team,
        carrier=np.c_[team, a],
        escort=np.c_[team, b],
        actual=np.c_[team, a, b],
        wrong=np.c_[team, u, v],
    )
    assert all(z.shape[0] == len(ix) and np.isfinite(z).all() for z in result.values())
    return result


if __name__ == "__main__":
    from plantcall16 import features

    d, h, _, _ = development()
    ix, _, x = features(d, h)
    n = len(load_forecasts()[0])
    z = cues(d, h, ix)
    np.testing.assert_allclose(z["team"][:, 0], x["state"][:, 10] > 1)
    assert (ix < n).sum() == 5831
    print({key: value.shape for key, value in z.items()})
    for name, use in (("scored", ix < n), ("extra", ix >= n)):
        print(
            name,
            "rows, escort, links, changed",
            use.sum(),
            int(z["team"][use, 0].sum()),
            z["team"][use, 1:].any(1).sum(),
            (z["actual"][use] != z["wrong"][use]).any(1).sum(),
        )
