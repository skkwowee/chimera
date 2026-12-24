"""Will a held but currently blocked bearing become playable within a second?"""

import numpy as np
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclasevaneguard16 import data, folds, options, predict, read, relay, store


def main():
    b, d, src, n, f, a, count, route = data()
    s = read("leave", store)
    ray = read("ray", relay)
    later = read("reveal", store)
    i, j, h = s["i"], s["j"], s["h"]
    m = s["mate"]
    ready = []
    allied = []
    clear = []
    for lag in ["16", "32", "48", "64"]:
        q = later["ready" + lag]
        ready.append(q[i, j, h])
        clear.append(later["clear" + lag][i, j, h])
        allied.append((q[i[:, None], m, h[:, None]] & s["friend"]).any(1))
    own = np.stack(ready, 1)
    other = np.stack(allied, 1)
    line = np.stack(clear, 1)
    both = own & other
    missing = np.isin(
        d.demo.to_numpy()[n["r"][i]], ["the-mongolz-vs-aurora-m1-dust2", "mouz-vs-the-mongolz-m1-ancient"]
    )
    eligible = ~s["visible"] & ~missing
    ix = np.flatnonzero(eligible)
    out = dict(ix=ix)
    for tag, z in dict(own=own, both=both, line=line).items():
        out[tag] = np.where(z.any(1), 16 * (z.argmax(1) + 1), 9999)
        print(tag, z[eligible].any(1).sum())
    out["hit"] = s["defender"]
    x = options(n, f, s, a, count)["current"]
    # Remove the two actor and two opponent activity flags from actor state.
    past = ray["wall32"] & ~ray["smoke32"]
    prev = later["clear-16"]
    old = np.c_[past[i, j, h], prev[i, j, h], past[i, h, j], prev[i, h, j]]
    pos = n["x"][:, -1, :, 2:5].astype(float)
    dist = np.linalg.norm(pos[i, j] - pos[i, h], axis=1)
    move = np.linalg.norm(n["x"][i, 0, j, 2:5] - n["x"][i, 0, h, 2:5], axis=1) - dist
    base = np.c_[x[:, :18], x[:, 22:], move.clip(-200, 200) / 100]
    geom = np.c_[base, old]
    tags = n["cue"].reshape(len(n["r"]), 2, 16, 10, 2).any(2)
    alt = rotate(f["live"])[i, h]
    owncue = tags[i, :, j].reshape(len(i), 4)

    def cue(g):
        rep = tags[i, :, g].reshape(len(i), 4)
        return np.c_[geom, owncue, rep, rep * np.exp(-dist[:, None] / 850)]

    for name, features in dict(motion=base, past=geom, real=cue(h), wrong=cue(alt)).items():
        for k, tr, te in folds(b, src):
            for label in ["line", "own", "hit", "both"]:
                out[k + name + label] = predict(
                    features[ix], out[label][ix] <= (128 if label == "hit" else 64), tr[:, i[ix]], te[i[ix]], 200
                )
        print(name)
    np.savez(store("line"), **out)


if __name__ == "__main__":
    main()
