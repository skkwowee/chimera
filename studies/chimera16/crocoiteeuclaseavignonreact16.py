"""Which listeners turn or slow after an opponent emits a demo cue? No audibility assumption."""

import numpy as np
from crocoiteeuclaseavignonfield16 import cache, read, sat, weave
from crocoiteeuclaselumenfield16 import rotate


def main():
    a = read("data", weave)
    z = read("field", sat)
    i, u, v = a["i"], a["u"], a["v"]
    live = np.zeros((len(a["r"]), 10), bool)
    live[i, u] = True
    alt = rotate(live)
    ids = np.full((*live.shape, 10), -1)
    ids[i, u, v] = np.arange(len(i))
    peer = ids[i, alt[i, u], v]
    assert (peer >= 0).all()
    fire, step = a["cues"][i, :, v].reshape(len(i), 4, 8, 2).any(2).transpose(2, 0, 1)

    def pool(x):
        out = np.zeros((len(live), x.shape[1]), "f")
        np.maximum.at(out, i, x)
        return out

    def response(src, old):
        speed = z["speed"][src]
        stop = np.maximum(0, speed[:, 0] - speed[:, 1] if old else speed[:, 1] - speed[:, 2])
        turn = np.maximum(0, z["pre" if old else "post"][src]).clip(0, 30) / 30
        aligned = z["align"][src, 1 if old else -1].max(1)
        return np.c_[turn, stop, aligned, turn * stop]

    out = {}
    current = response(np.arange(len(i)), False)
    hidden = ~z["wall"][:, :3].any(1)
    dist = np.exp(-z["dist"] / 800)
    out["base"] = pool(np.c_[current, hidden[:, None] * current, dist[:, None] * current])
    for tag, source, react, binid in [
        ("true", np.arange(len(i)), current, 1),
        ("swap", z["other"], current, 1),
        ("peer", np.arange(len(i)), response(peer, False), 1),
        ("earlier", np.arange(len(i)), response(np.arange(len(i)), True), 1),
        ("late", np.arange(len(i)), current, 3),
    ]:
        for cue, q in [("gun", fire), ("step", step)]:
            pulse = q[source, binid] & ~q[source, :binid].any(1)
            out[tag + cue] = pool(np.c_[react * pulse[:, None], react * (pulse * dist * hidden)[:, None]])
    out["gun"] = fire[:, 1] & ~fire[:, 0]
    out["step"] = step[:, 1] & ~step[:, 0]
    out["hidden"] = hidden
    out["reaction"] = current
    np.savez(cache("react"), **out)


if __name__ == "__main__":
    main()
