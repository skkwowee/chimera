"""Can defenders get back in time? Compare two-site pressure at different horizons.

Forecast from cutoff only. Use directed distances to both objective
regions, including a C4 recovery detour whenever an origin is available.
The new site choice tilts the two-site contrast toward shorter C4 travel.
For each possible destination allow players time to move while the C4
travels there. Assign each side to the two sites in proportion to the
same soft preference. This is a hypothetical spectator calculation.
Neither intended path nor actual reaction time is observed.
"""

import numpy as np
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from leanclock16 import build, core
from scipy.special import expit


def models(d, h):
    pre, state, old, z = build(d, h)
    with np.load(OUT / "pressgrid-local.npz") as f:
        dist = f["dist"][:, :, -1, :, 0].astype(float)
        live = f["live"]
        c = f["carrier"]
    r = np.arange(len(d))[:, None]
    peer = rotate(live)
    alt = c[r, peer] & live
    late = 3 * np.exp(-z["left"].clip(0) / 30)
    length = z["travel"]
    held = z["held"]
    wrong = np.where(held[:, None], (dist * alt[:, None]).sum(2), length)
    known = z["known"]
    access = np.exp(-dist / 1200) * live[:, None]
    raw = access[:, 0] - access[:, 1]
    spread = raw[:, :5].sum(1)
    guard = raw[:, 5:].sum(1)
    delta = late * (spread - guard)
    drop = known & ~held

    def preference(travel):
        offset = ((travel[:, 1] - travel[:, 0]) / 1600).clip(-2, 2) * known
        return np.tanh(2 * spread + offset)

    choice = preference(length)
    tilt = delta * choice
    np.testing.assert_allclose(tilt, old["tilt"][:, 0], atol=1e-10)
    other = preference(wrong)
    quiet = old["continuous"][:, 0]
    loss = z["tight"]
    budget = old["mixed"][:, 1:]
    race = late * z["race"]
    travel = np.c_[budget, race]
    team = np.where(np.arange(10) < 5, 1.0, -1.0)
    hp = h[:, -1, :, 5] / 100
    gear = (h[:, -1, :, 7] / 5000).clip(0, 1)
    ready = np.load(OUT / "readystate-local.npy", mmap_mode="r")[:, -1]
    weapon = (ready[..., 0] >= 4) & (ready[..., 1] > 0) & (ready[..., 2] == 0)
    cap = 0.45 + 0.25 * hp + 0.2 * gear + 0.1 * weapon

    def weighted(x):
        return (raw * team * x).sum(1) * late * choice

    def available(allowance, rev=False):
        # Approximate a simultaneous commitment on either site. A player
        # 400 units from arrival at the commitment horizon counts as half.
        val = expit((400 + allowance[:, :, None] - dist) / 350) * live[:, None]
        a = val[:, 0] - val[:, 1]
        t = a[:, :5].sum(1)
        ct = a[:, 5:].sum(1)
        return late * choice * (t + ct if rev else t - ct)

    def horizon(v):
        return np.where(known[:, None], v, 0).clip(0, 3000) * 0.65

    shift = horizon(length)
    arrive = available(shift)
    trial = np.c_[tilt, travel]
    mix = np.c_[quiet, travel]
    book = dict(
        contrast=old["contrast"],
        continuous=old["continuous"],
        mixed=old["mixed"],
        race=mix,
        choice=trial,
        neutral=np.c_[delta * other, travel],
        opposite=np.c_[delta * preference(length[:, ::-1]), travel],
        hold=np.c_[np.where(held, tilt, quiet), travel],
        discount=np.c_[tilt * (1 - loss), travel],
        early=np.c_[tilt, travel, tilt * drop],
        count=np.c_[trial, tilt * z["small"]],
        skilled=np.c_[weighted(cap), travel],
        peer=np.c_[weighted(cap[r, peer]), travel],
        arrival=np.c_[trial, arrive],
        only_arrival=np.c_[arrive, travel],
        swap=np.c_[trial, available(shift, True)],
        other_time=np.c_[trial, available(horizon(wrong))],
        fixed=np.c_[trial, available(np.full_like(shift, 700))],
        no_delay=np.c_[trial, available(np.zeros_like(shift))],
        go=np.c_[trial, tilt * expit((1250 - length.min(1)) / 350) * known],
        no_clock=np.c_[tilt, travel[:, 2:]],
        no_race=np.c_[tilt, budget],
    )
    return pre, state, book, z


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    pre, state, book, _ = models(d, h)
    controls = [(k, "continuous") for k in ("contrast", "mixed", "race", "choice", "arrival", "go", "discount")]
    controls.extend((k, "choice") for k in book if k not in ("choice", "contrast", "continuous"))
    controls.extend(("arrival", k) for k in ["fixed", "no_delay", "swap", "other_time"])
    controls.extend([("skilled", "peer"), ("choice", "base"), ("choice", "mixed"), ("arrival", "base")])
    core(d, dev, pre, state, book, controls, "leanforce")


if __name__ == "__main__":
    main()
