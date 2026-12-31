"""Trade risk after a death-free half second. Development spectator only."""

import numpy as np
from gapfresh16 import rotate
from worldopenrisk16 import OUT, degrees, load, rays
from worldreturnrisk16 import score


def cohort():
    d, x, k, age, stop = load()
    eligible = ((x[:, 1, :, 5] > 0) & (np.arange(10) // 5 != k[:, None] // 5)).any(1)
    use = eligible & (stop > 32)
    print("initial, retained", eligible.sum(), use.sum(), flush=True)
    d = d.loc[use].reset_index(drop=True).rename(columns={"trigger_row": "kill_row", "trigger_tick": "kill_tick"})
    old, now = x[use, 1], x[use, 5]
    np.testing.assert_array_equal(old[:, :, 5] > 0, now[:, :, 5] > 0)
    np.testing.assert_array_equal(old[:, :, 5] > 0, x[use, 3, :, 5] > 0)
    return d, old, now, k[use], age[use]


def events(d, k, enemy, *, identity=False):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    # Round bounds for labels only.
    from worldpreaim16 import ROOT

    end = np.zeros(len(k), int)
    for (s, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(ROOT / f"{s}_{demo}.npz") as z:
            lookup = dict(zip(zip(z["r"], z["t"], z["p"], strict=True), z["remaining"], strict=True))
            end[ix] = [lookup[a] for a in zip(d.kill_row.iloc[ix], d.kill_tick.iloc[ix], k[ix], strict=True)]
    assert (end > 32).all()
    delay = np.full(len(k), 999)
    responder = np.full(len(k), 10)
    fire = np.zeros((2, len(k), 10))
    for j, (key, t) in enumerate(zip(d.kill_row, d.kill_tick, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, stamp, s, b, gun, kind, _ = log[lo:hi].T
        dt = stamp - t
        assert not ((kind == 1) & (dt > 0) & (dt <= 32)).any()
        valid = (s >= 0) & (s < 10)
        for i, offset in enumerate([0, 32]):
            shot = valid & (kind == 2) & (gun == 1) & (dt <= offset) & (dt > offset - 32)
            np.maximum.at(fire[i, j], s[shot], np.exp((dt[shot] - offset) / 8))
        death = (kind == 1) & (dt > 32) & (dt <= min(352, end[j])) & (b == k[j]) & valid
        assert death.sum() <= 1
        if death.any() and enemy[j, s[death].item()]:
            delay[j] = dt[death].item() - 32
            responder[j] = s[death].item()
    if identity:
        return delay, fire, responder
    return delay, fire


def run(*, extension=None):
    d, old, now, k, age = cohort()
    n = len(k)
    r = np.arange(n)
    live = now[:, :, 5] > 0
    enemy = live & (np.arange(10) // 5 != k[:, None] // 5)
    ally = live & ~enemy
    peer = rotate(ally)[r, k]
    delay, fire = events(d, k, enemy)

    def snapshot(x, t, shots):
        wall, fog = rays(d, x, (age + t) / 64)
        clear = wall & ~fog & (x[:, :, 14, None] < 0.1)
        ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
        aim = clear * np.exp(-degrees(x) / 16) * ready[:, :, None]
        inc = aim[r, :, k] * enemy
        out = aim[r, k] * enemy
        near = np.exp(-np.linalg.norm(x[:, :, :3] - x[r, k, None, :3], axis=2) / 600)
        blocks = [np.ones(n), (age + t) / 6400, k >= 5, x[r, k, 5] / 100, x[r, k, 7] / 5000, ready[r, k], shots[r, k]]
        for mask in (enemy, ally):
            blocks.extend(
                [
                    mask.sum(1),
                    (mask * x[:, :, 5]).sum(1) / 100,
                    (mask * x[:, :, 7]).sum(1) / 5000,
                    (mask * shots).max(1),
                    (mask * near * (np.arange(10) != k[:, None])).max(1),
                ]
            )
        return (
            np.c_[
                np.column_stack(blocks),
                (clear[r, :, k] * enemy).sum(1),
                inc.max(1),
                out.max(1),
                (inc * (1 - out)).max(1),
                (inc * shots).max(1),
            ],
            wall[r, :, k] & enemy,
            clear[r, :, k] & enemy,
            inc,
            (fog[r, :, k], x[:, :, 14] >= 0.1, np.exp(-degrees(x)[r, :, k] / 16) * ready * enemy),
        )

    start, prev, initial_clear, prior, early = snapshot(old, 0, fire[0])
    current, seen, final_clear, threat, late = snapshot(now, 32, fire[1])
    if extension is not None:
        return extension(
            d, delay, enemy, start, current, prev, seen, initial_clear, final_clear, prior, threat, early, late
        )
    held = now.copy()
    held[r, k, :3] = old[r, k, :3]
    frozen = rays(d, held, (age + 32) / 64)[0][r, :, k] & enemy
    both = np.c_[current, start[:, 3:]]

    def movement(j):
        lost = frozen & ~seen
        gained = seen & ~frozen
        step = np.linalg.norm(now[r, j, :3] - old[r, j, :3], axis=1) / 125
        return np.c_[step, (lost * prior).max(1), (gained * threat).max(1), lost.sum(1), gained.sum(1)]

    history = np.c_[both, (prev & ~seen).sum(1), (seen & ~prev).sum(1), (prior * threat).max(1)]
    move = movement(k)
    # Rotate the assignment of lost/gained exposure to living opposing players.
    perm = np.where(enemy, rotate(enemy), np.arange(10))
    np.testing.assert_array_equal(np.sort(perm, axis=1), np.broadcast_to(np.arange(10), perm.shape))
    wrong = move.copy()
    wrong[:, 1] = ((frozen & ~seen)[r[:, None], perm] * prior).max(1)
    wrong[:, 2] = ((seen & ~frozen)[r[:, None], perm] * threat).max(1)
    swapped = prev[r[:, None], perm]
    rotated = np.c_[both, (swapped & ~seen).sum(1), (seen & ~swapped).sum(1), (prior[r[:, None], perm] * threat).max(1)]
    np.testing.assert_array_equal(history[enemy.sum(1) == 1], rotated[enemy.sum(1) == 1])
    bank = dict(
        start=start,
        current=current,
        both=both,
        history=history,
        rotated=rotated,
        lines=history[:, :-1],
        persistence=np.c_[both, history[:, -1]],
        move=np.c_[history, move],
        wrong=np.c_[history, wrong],
        speed=np.c_[history, move[:, 0]],
        peer=np.c_[history, movement(peer)[:, 0]],
    )
    print(
        "lost gained rapid five",
        (frozen & ~seen).any(1).sum(),
        (seen & ~frozen).any(1).sum(),
        (delay <= 64).sum(),
        (delay <= 320).sum(),
        flush=True,
    )
    pairs = [
        ("start", "start"),
        ("current", "start"),
        ("both", "current"),
        ("history", "both"),
        ("history", "rotated"),
        ("rotated", "both"),
        ("lines", "both"),
        ("persistence", "both"),
        ("history", "lines"),
        ("speed", "history"),
        ("peer", "history"),
        ("speed", "peer"),
        ("move", "speed"),
        ("move", "current"),
        ("move", "wrong"),
        ("wrong", "speed"),
    ]
    score(
        d,
        bank,
        delay,
        pairs,
        [("all", np.ones(n, bool)), ("choice", (peer != k) & (enemy.sum(1) > 1))],
        [(1, 1), (1, 5), (32, 5)],
        "worldfallback16_scores.csv",
    )


if __name__ == "__main__":
    run()
