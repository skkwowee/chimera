"""Reconstruct C4 status from past inventory landmarks, observed drops and pickups."""

import numpy as np
from crocoiteeuclasenorthfield16 import coverage, rotate
from crocoiteeuclasenorthnav16 import OUT, load, store


def status(d, z):
    meta = d.iloc[z["r"]].reset_index(drop=True)
    stamps = z["t"] - z["start"]
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :5, 0]
    carrier = np.full(len(meta), -1)
    age = np.full(len(meta), 10000)
    dropped = np.zeros(len(meta), bool)
    recent = np.zeros(len(meta), bool)
    groups = d.groupby(["series", "demo", "round"]).indices
    for (series, demo), rows in meta.groupby(["series", "demo"]).indices.items():
        log = np.load(OUT / "forkdrops_local" / f"{series}_{demo}.npy")
        for rnd, indices in meta.iloc[rows].groupby("round").indices.items():
            ids = groups[series, demo, rnd]
            tick = d["seconds"].to_numpy()[ids] * 64
            events = log[log[:, 0] == rnd]
            for i in rows[indices]:
                now = stamps[i]
                valid = np.where(tick <= now)[0]
                last = -1
                if len(valid):
                    a = valid[tick[valid].argmax()]
                    last = tick[a]
                    c = inv[ids[a]]
                    assert c.sum() <= 1
                    if c.sum():
                        carrier[i] = c.argmax()
                past = events[events[:, 1] <= now]
                if len(past):
                    e = past[past[:, 1].argmax()]
                    # Ignore future pickup identities and round-end fields.
                    if e[1] > last:
                        last = e[1]
                        carrier[i] = -1
                        dropped[i] = not e[6]
                    if e[4] > 0 and last < e[1] + e[4] <= now:
                        last = e[1] + e[4]
                        carrier[i] = e[5]
                        dropped[i] = False
                        recent[i] = True
                if last >= 0:
                    age[i] = now - last
    alive = z["live"][np.arange(len(meta)), carrier.clip(0)]
    lost = (carrier >= 0) & ~alive
    carrier[lost] = -1
    assert (age >= 0).all()
    print(
        "read",
        len(meta),
        "known",
        (carrier >= 0).sum(),
        "drop",
        dropped.sum(),
        "lost",
        lost.sum(),
        "pickup",
        recent.sum(),
    )
    return carrier, age, dropped, lost, recent


def main():
    _, _, d, _ = load()
    with np.load(store("nav")) as f:
        z = dict(f)
    c, age, drop, lost, recent = status(d, z)
    live = z["live"]
    guard = coverage(z)["guard"]
    r = np.arange(len(c))
    elapsed = (z["t"] - z["start"]) / 64
    time = (115 - elapsed).clip(0)
    late = np.exp(-time / 20)
    out = dict(carrier=c, age=age)
    known = c >= 0
    status1 = np.c_[known, drop, lost, recent, np.minimum(age / 320, 1), age >= 10000]
    out["status"] = np.c_[status1, status1 * late[:, None]]
    nav = z["dist"][:, 1, :, :, 0]
    site = np.exp(-nav / 850) * live[:, :, None]
    near = site[:, :5].max(1)
    defend = site[:, 5:].max(1)
    out["time"] = np.c_[late, late * near.max(1), late * defend.max(1), late * (near - defend).max(1)]
    for name, slot in (("carry", c.clip(0)), ("wrong", rotate(live)[r, c.clip(0)]), ("line", c.clip(0))):
        path = z["dist"][r, 1, slot, :, int(name == "line")]
        reach = np.exp(-path / 850)
        first = path.argmin(1)
        gate = (guard[r, slot, first] * live[:, 5:]).max(1)
        value = reach.max(1)
        ally = site[:, :5][r, :, first].sum(1) - site[r, slot, first]
        gap = value - defend[r, first]
        # Travel slack is a proxy. It ignores waiting and utility.
        slack = time - 3.2 - path.min(1) / 230
        panic = np.clip((8 - slack) / 8, 0, 1)
        issue = z["state"][r, slot, 0]
        out[name] = (
            np.c_[value, value**3, defend[r, first], gap, ally, value * gate, late * value, panic, panic * gate, issue]
            * known[:, None]
        )
    np.savez(store("bomb"), **out)


if __name__ == "__main__":
    main()
