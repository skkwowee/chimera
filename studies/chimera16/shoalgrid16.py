"""Formation and support around each of fifty prospective gun duels.

Use only development observations at or before the pause. An ordered
contest always points from potential shooter I to target J. A helper is
a living teammate of I other than I. Measure how far forward I is along
allied aim and actual movement, then how easily an ally could contest J
from another angle. The common-target term uses helper readiness, static
paths and a current or projected firing line. It describes opportunity.
No answer, perception or intention is known.

Lag moves the one-second movement window back one second. Stale cue
responses reuse this earlier interval, with a half-second for cues
followed by a half-second for the response. Opposing steps use the last
message per emitter per half second and distance to interpolated
listener position at the emission. Opposing gunfire uses emissions and
ignores actual audibility. Smoke, flash, possible vision, HP exchange
and readiness are demo estimates. Hold current roster fixed throughout.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gapfresh16 import rotate
from gapvoice16 import steps
from history16 import DEST, OUT, development
from islegrid16 import FILE as LINKS
from islegrid16 import I, J
from oaknet16 import read

FILE = OUT / "shoalgrid-local.npz"
REV = J * 5 + I % 5


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1)


def build(z, h):
    r = z["r"]
    n = len(r)
    live = z["live"]
    row = np.arange(n)[:, None]
    valid = live[:, I] & live[:, J]
    peer = rotate(live)
    same = np.arange(10)[:, None] // 5 == np.arange(10) // 5
    ally = live[:, None] & live[:, :, None] & same & ~np.eye(10, dtype=bool)
    poses = h[r, -5:]
    path = np.load(OUT / "pairpaths-local.npy", mmap_mode="r")[r]
    with np.load(LINKS) as f:
        np.testing.assert_array_equal(f["r"], r)
        np.testing.assert_array_equal(f["valid"], valid)
        edge = f["base"]
        forward = f["front"][:, :, :2]
    with np.load(OUT / "pastview-local.npz") as f:
        seen = f["possible"][r, -4:]
        smoke = f["smoke"][r, -4:]
        blind = f["flash"][r, -4:] > 0
    with np.load(OUT / "fireclock-local.npz") as f:
        fire = f["counts"][r, -4:] > 0
    step = steps(h, r, np.load(OUT / "demosound-local.npz")["events"][r, -4:, :, 1]) > 0
    pain = np.load(DEST / "contact_local.npy", mmap_mode="r")[r, -4:]
    np.testing.assert_array_equal(seen[:, -1, I, J] & valid, edge[:, :, 9])
    np.testing.assert_array_equal(live, poses[:, -1, :, 5] > 0)
    loc = poses[:, -1, :, :3]
    delta = loc[:, None] - loc[:, :, None]
    np.testing.assert_allclose(np.linalg.norm(delta, axis=-1), path[:, 1, :, :, 0], atol=0.001)
    straight, undirected, ok, directed, trust = path[:, 1].transpose(3, 0, 1, 2)
    current = directed[:, I, J]
    prev = path[:, 0, I, J, 3]
    direct = straight[:, I, J]
    narrow = np.exp(-current / 650)

    def bank(*cols):
        return np.stack(cols, axis=2).astype("f") * valid[:, :, None]

    # Bound graph jumps by total physical motion plus snap tolerance.
    travel = np.linalg.norm(loc - poses[:, -3, :, :3], axis=2)
    limit = travel[:, I] + travel[:, J] + 35
    progress = (prev - current).clip(-limit, limit) / 400
    pathblock = bank(
        current / 2500,
        narrow,
        undirected[:, I, J] / 2500,
        (current - direct) / 1500,
        (current - undirected[:, I, J]) / 1000,
        trust[:, I, J],
        ok[:, I, J],
        progress,
        progress * narrow,
        narrow * edge[:, :, 2],
        np.abs(delta[:, I, J, 2]) / 250,
        np.exp(-direct / 500) - narrow,
    )

    def formation(k):
        pos = poses[:, k, :, :3]
        vect = unit(pos[:, :, None, :2] - pos[:, None, :, :2])
        step = pos[:, :, :2] - poses[:, k - 2, :, :2]
        yaw = np.deg2rad(poses[:, k, :, 3])
        aim = np.stack([np.cos(yaw), np.sin(yaw)], -1)
        facing = (vect * aim[:, None]).sum(3)
        speed = (vect * step[:, None]).sum(3) / 250
        reach = np.exp(-np.linalg.norm(pos[:, :, None] - pos[:, None], axis=3) / 850) * ally
        side = (vect * aim[:, :, None]).sum(3)

        def count(v):
            return (v * reach).sum(2)

        mass = reach.sum(2)
        avg = count(facing) / mass.clip(min=0.15)
        lead = count(speed)
        lean = count(side)
        center = (step * aim).sum(2) / 250
        attack = -(step[:, I] * vect[:, I, J]).sum(2) / 250
        closing = attack + attack[:, REV]
        return bank(
            mass[:, I],
            avg[:, I],
            lead[:, I],
            lean[:, I],
            center[:, I],
            attack,
            closing,
            attack * avg[:, I],
            count(facing * side)[:, I],
            count(np.maximum(speed, 0) * facing)[:, I],
        )

    # Angular separation at J is zero for helpers directly behind I.
    # Keep pressure at J distinct from formation relative to the team.
    bearings = unit(delta)
    aim = edge[:, :, 2]
    ready = edge[:, :, 16]
    lane = np.maximum(edge[:, :, 9], forward.max(2) * 0.7)
    ability = ready * (0.25 + 0.75 * aim) * (0.2 + 0.8 * lane)
    effect = np.zeros((n, 10, 10), "f")
    effect[:, I, J] = ability
    opportunity = np.zeros((n, 10, 10), "f")
    opportunity[:, I, J] = lane * ready

    def coverage():
        out = []
        for i, j in zip(I, J, strict=True):
            near = ally[:, i] * np.exp(-directed[:, i] / 800)
            wt = near * np.exp(-directed[:, j] / 1200)
            sep = (1 - (bearings[:, j, i, None] * bearings[:, j]).sum(2)).clip(0, 2) * 0.5
            adv = (directed[:, j] - directed[:, j, i, None]) / 800
            lead = wt * np.tanh(adv)
            answer = near * effect[:, :, j]
            out.append(
                np.stack(
                    [
                        near.sum(1),
                        wt.sum(1),
                        lead.sum(1),
                        lead.max(1),
                        answer.max(1),
                        (wt * sep).max(1),
                        (answer * sep).max(1),
                        (near * opportunity[:, :, j]).max(1),
                    ],
                    1,
                )
            )
        return np.stack(out, 1).astype("f") * valid[:, :, None]

    def reaction(k):
        # Every cue precedes the motion used for its response.
        sound = step[:, k - 1, J, I]
        shot = fire[:, k - 1, J]
        contact = seen[:, k - 1, I, J]
        hit = pain[:, k - 1, J, I] > 0
        signal = sound | shot | contact | hit
        start = poses[:, k - 1]
        end = poses[:, k]
        turn = np.exp(-degrees(end)[:, I, J] / 25) - np.exp(-degrees(start)[:, I, J] / 25)
        toward = unit(start[:, J, :3] - start[:, I, :3])
        push = ((end[:, I, :3] - start[:, I, :3]) * toward).sum(2) / 125
        impaired = blind[:, k - 1, I] | smoke[:, k - 1, I, J]
        return bank(
            *(v.astype("f") for v in [sound, shot, contact, hit]),
            sound * turn,
            shot * turn,
            contact * turn,
            hit * turn,
            signal * push,
            signal * turn * impaired,
            signal * turn * (~impaired),
            sound * push,
        )

    form = formation(-1)
    help_ = coverage()
    react = reaction(-1)

    def shifted(block, idx):
        return block[row, idx] * valid[:, :, None]

    blocks = dict(
        paths=pathblock,
        form=form,
        lag=formation(-3),
        support=help_,
        react=react,
        prior=reaction(-3),
        peer=shifted(form, peer[:, I] * 5 + J % 5),
        mismatch=shifted(help_, I * 5 + peer[:, J] % 5),
        swap=shifted(react, peer[:, I] * 5 + J % 5),
    )
    for b in blocks.values():
        assert b.shape[:2] == valid.shape and np.isfinite(b).all() and not b[~valid].any()
        assert b.dtype == np.float32
    for b, k in [("peer", "form"), ("mismatch", "support"), ("swap", "react")]:
        np.testing.assert_allclose(blocks[b].astype(float).sum(1), blocks[k].astype(float).sum(1), atol=1e-6)
    return blocks


def main():
    z = read()
    d, h = development()[:2]
    b = build(z, h)
    np.savez(FILE, r=z["r"], **b)
    rows = []
    for name, k in [("all", np.arange(len(z["r"]))), *d.iloc[z["r"]].groupby("map").indices.items()]:
        p = b["paths"][k]
        rows.append(
            dict(
                map=name,
                pauses=len(k),
                pairs=(z["live"][k][:, I] & z["live"][k][:, J]).sum(),
                nearby=(p[:, :, 1] > np.exp(-1)).sum(),
                detour=(p[:, :, 3] > 1 / 3).sum(),
                step=(b["react"][k, :, 0] > 0).sum(),
                line=(b["support"][k, :, 7] > 0).sum(),
                turn=(b["react"][k, :, 4] > 0.1).sum(),
            )
        )
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(OUT / "shoalgrid.csv", index=False)


if __name__ == "__main__":
    main()
