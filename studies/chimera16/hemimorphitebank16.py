"""Hemimorphite. Other casualties, measured at three preplant clocks.

Rhodonite and Scorodite development cohorts, same clocks and absolute
two-second endpoint. Forecast either side losing at least one additional
player, excluding both duelists and all players dead at the read.
Include every cause through round end. All 16 outcomes combine the same
two duelists and two additional-loss flags. Order the wounded side first.
Use static rays, smoke and reported flash proxies. Shared telemetry is
for spectator analysis. A shot or line cannot establish perception.
Keep outcomes and future time fields apart from the design.
"""

import numpy as np
from history16 import OUT
from rhodonitecue16 import design, load, setup
from scoroditebank16 import AGES, sounds
from scoroditebank16 import read as previous
from scoroditevalue16 import SLOT, blocks, degrees, rotate, sight

FILE = OUT / "hemimorphitebank-context-local.npz"


def read():
    with np.load(FILE) as f:
        return dict(f)


def signal(z):
    # Assess opponent-to-player exposure, ally protection and
    # opportunities to fire on someone aiming at a teammate.
    x = z["cur"]
    prev = z["x"][:, 3]
    mask = z["other"]
    pair = z["pair_mask"]
    face = sight(z)
    move = np.linalg.norm(x[:, :, :2] - prev[:, :, :2], axis=2)
    seen = face & ~(x[:, :, 14] > 0)[:, :, None]
    live = z["live"]
    readiness = (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    recent = np.exp(-z["age16"] / 8)
    rho = rotate(mask)
    ally = mask[:, None] & z["team"]
    row = np.arange(len(x))[:, None]
    pressure = {}
    for name in ("now", "wrong", "ago", "noeye"):
        q = x.copy()
        pos = np.where(mask, rho, SLOT) if name == "wrong" else np.broadcast_to(SLOT, mask.shape)
        q[:, :, 3:5] = x[row, pos, 3:5] if name != "ago" else prev[:, :, 3:5]
        vis = seen if name != "noeye" else live[:, :, None] & live[:, None, :] & ((SLOT // 5)[:, None] != SLOT // 5)
        error = degrees(q)
        clear = np.exp(-error / 6) * vis
        strength = clear * (0.5 + 0.5 * readiness[row, pos])[:, :, None] * (1 + recent[row, pos])[:, :, None]
        danger = strength.max(1)
        answer = strength.max(2)
        outside = strength * mask[:, None, :]
        inside = strength * pair[:, None, :]
        incoming = outside * pair[:, :, None]
        direct = inside * mask[:, :, None]
        ownrisk = (outside * mask[:, :, None]).max(1)
        # Third dimension is a target's attacker. Other teammates can
        # themselves be targeting that attacker.
        watch = (strength * mask[:, :, None]).sum(1)[:, None, :] - strength
        rescue = (strength.transpose(0, 2, 1) * watch.clip(min=0)).max(2)
        exposed = (strength.transpose(0, 2, 1) * (1 - clear)).max(2)
        focus = (direct * incoming.transpose(0, 2, 1)).max(2)
        weakness = x[:, :, 5] < 30
        groups = [
            danger,
            answer,
            ownrisk,
            incoming.max(1),
            direct.max(2),
            rescue,
            exposed,
            focus,
            danger * weakness,
            danger * answer,
            danger * direct.max(2),
            danger * recent[row, pos],
            danger * (move[row, pos] < 8),
            danger * np.minimum(move[row, pos], 36) / 36,
        ]
        pooled = np.stack([(ally * val[:, None]).max(2) for val in groups], -1)
        pressure[name] = pooled
    return pressure


def prepare():
    d, t = load()
    g = previous()
    events = np.load(OUT / "popfire-local.npz")["events"]
    keep = []
    for a in AGES:
        h = g["age"] == a
        ix = g["idx"][h]
        z = {k: v[ix] for k, v in t.items()}
        for k in ("r", "tick", "i", "j", "win", "pair"):
            np.testing.assert_array_equal(z[k], g[k][h])
        frame = d.iloc[z["r"]].reset_index(drop=True)
        frame["seconds"] = (z["tick"] + a - z["start"]) / 64
        z["frame"] = frame
        if a == 8:
            sounds(z, events, a)
        if a == 0:
            old = design(z, frame, a)
        update = old if a == 0 else design(z, frame, a)
        # The imported functions use the +16 slot for the current
        # reading and the +8 slot for the preceding pose.
        idx = 2 + a // 8
        z["cur"] = z["x"][:, idx].copy()
        z["x"][:, 3:5] = z["x"][:, idx - 1 : idx + 1].copy()
        for k in ("n", "age"):
            z[k + "16"] = z[k + str(a)]
        past = {k: v[ix] for k, v in old.items()}
        base, forms, _, _ = setup(z, a, past, update)
        z["live"] = z["cur"][:, :, 5] > 0
        z["pair_mask"] = (z["j"][:, None] == SLOT) | (z["i"][:, None] == SLOT)
        z["other"] = z["live"] & ~z["pair_mask"]
        z["team"] = np.stack([z["own"], ~z["own"]], 1)
        z["size"] = (z["live"][:, None] & z["team"]).sum(2)
        active = z["other"][:, None] & z["team"]
        loss = np.where(active, z["lag"][:, None], 999).min(2)
        lost = loss <= 128
        assert (z["size"] > 0).all() and not (lost & (z["size"] == 1)).any()
        assert (loss > a).all()
        budget, static, styles, duel = blocks(z)
        p = signal(z)
        print("clock", a, len(ix), lost.sum(0), lost.all(1).sum(), flush=True)
        keep.append(
            dict(
                budget=budget,
                static=static,
                full=styles["full"],
                misplaced=styles["wrong"],
                duel=duel,
                size=z["size"],
                lost=lost,
                loss=loss,
                **{k: v.astype("f") for k, v in p.items()},
            )
        )
        yield a, base, forms["full"]
    result = {k: np.concatenate([v[k] for v in keep]) for k in keep[0]}
    result.update({k: g[k] for k in ("r", "tick", "i", "j", "win", "pair", "age", "idx", "trade")})
    return result


def main():
    gen = prepare()
    values = {}
    while True:
        try:
            a, base, full = next(gen)
        except StopIteration as e:
            z = e.value
            break
        values["base" + str(a)] = base
        values["add" + str(a)] = full
    np.savez_compressed(FILE, **z, **values)


if __name__ == "__main__":
    main()
