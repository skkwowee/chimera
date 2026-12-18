"""Can a ready teammate respond to the particular defender threatening the carrier?

Compare exactly matched defenders with a rotation among live defenders.
Permute helper readiness only among live noncarriers. Projection uses
static torso rays over 16 movement alternatives, with smoke and flash
frozen at cutoff. No future shots or actual trades are used.
"""

import numpy as np
from competition16 import degrees
from forkmix16 import inputs
from forkreserve16 import evaluate
from history16 import OUT, load_forecasts
from social16 import peer_index


def design(d, h):
    ix, x = inputs(d, h)
    state = h[ix, -1]
    live = state[..., 5] > 0
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0]
    c = inv.argmax(1)
    r = np.arange(len(ix))
    support = live.copy()
    support[r, c] = False
    peer = peer_index(support)
    kind, ammo, reload = np.load(OUT / "readystate-local.npy")[ix, -1].transpose(2, 0, 1)
    ready = (kind >= 4) & (ammo > 0) & (reload == 0) & live
    swap = np.take_along_axis(ready, peer, 1)
    np.testing.assert_array_equal(swap[r, c], ready[r, c])
    np.testing.assert_array_equal(swap.reshape(-1, 2, 5).sum(2), ready.reshape(-1, 2, 5).sum(2))
    raw = np.load(OUT / "pastview-local.npz")
    now = raw["possible"][ix, -1]
    smoke = raw["smoke"][ix, -1]
    blind = raw["flash"][ix, -1] > 0
    paths = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")[ix, :, 0, 0].mean((2, 3)).reshape(-1, 10, 5)
    aim = np.exp(-degrees(state) / 15)
    guard = now[r, :, c][:, 5:]
    helper = now[:, :5, 5:] & support[:, :5, None]
    projected = paths[r, 5:, c] * (~smoke[r, :, c][:, 5:]) * (~blind[:, 5:])
    trade = paths[:, :5] * (~smoke[:, :5, 5:]) * (~blind[:, :5, None]) * support[:, :5, None]
    # Keep current opportunities alongside hypothetical peeks, attenuated by aim error.
    danger = np.maximum(guard, projected * (0.25 + 0.75 * aim[r, :, c][:, 5:]))
    help_score = np.maximum(helper, trade * (0.25 + 0.75 * aim[:, :5, 5:]))
    assert not danger[~live[:, 5:]].any()
    assert not help_score[~support[:, :5]].any()
    tally = np.c_[x["both"], ready.reshape(-1, 2, 5).sum(2), ready[r, c]]
    context = np.c_[
        tally,
        guard.sum(1),
        helper.sum((1, 2)),
        danger.max(1),
        help_score.sum((1, 2)) / 5,
        (danger * help_score.max(1)).max(1),
        (guard & helper.any(1)).any(1),
    ]

    def fields(shooter, ally, rotate=False):
        threat = danger * shooter[:, 5:]
        reply = (help_score * ally[:, :5, None]).max(1)
        direct = (helper & ally[:, :5, None]).any(1)
        if rotate:
            reply = np.take_along_axis(reply, peer[:, 5:] - 5, 1)
            direct = np.take_along_axis(direct, peer[:, 5:] - 5, 1)
        return np.c_[
            context,
            threat.max(1),
            reply.max(1),
            threat.sum(1),
            reply.sum(1),
            (threat * reply).max(1),
            (threat * (1 - reply)).max(1),
            (guard & shooter[:, 5:] & direct).any(1),
        ]

    test = ix < len(load_forecasts()[0])
    print(
        "windows, present sight threat, direct support, projected support",
        test.sum(),
        guard[test].any(1).sum(),
        (guard & helper.any(1))[test].any(1).sum(),
        ((danger * help_score.max(1))[test] > 0.05).any(1).sum(),
        flush=True,
    )
    return ix, dict(
        routes=x["both"],
        counts=tally,
        context=context,
        actual=fields(ready, ready),
        helper=fields(ready, swap),
        shooter=fields(swap, ready),
        opponent=fields(ready, ready, True),
    )


if __name__ == "__main__":
    evaluate(design, [(k, "actual") for k in ("counts", "context", "helper", "shooter", "opponent")], "forkready.csv")
