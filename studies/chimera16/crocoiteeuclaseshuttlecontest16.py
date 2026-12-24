"""Estimate contested tap probability given initiation and direct win with T bomb angles."""

import numpy as np
from crocoiteeuclaseshuttlegate16 import data, folds, predict, read, store, weave


def main():
    b, *_ = data()
    h = read("data", weave)
    s = read("access", store)
    q = read("watch", store)
    r = h["r"]
    i = np.arange(len(r))
    hit = s["who"] >= 0
    contact = s["contact"]
    won = h["win"] == 0
    assert not (contact & ~hit).any()
    line = np.c_[h["rich"], q["line"].any(1), q["line"].sum(1)]
    designs = dict(base=h["rich"], line=line)
    for key in ["now", "old", "fake"]:
        designs[key] = np.c_[line, q[key]]
    out = {}
    for tag, x in designs.items():
        for k, tr, te in folds(b, h["src"]):
            for task, y, ids in [
                ("win", won, i),
                ("contact", contact, i[hit]),
                ("fight", won, i[contact]),
                ("clear", won, i[hit & ~contact]),
            ]:
                test = te[: int(h["size"])]
                if task == "clear":
                    weights = tr[:, ids] / np.bincount(r)[r[ids]]
                    out[k + tag + task] = ((weights @ won[ids] + 0.5) / (weights.sum(1) + 1))[test]
                else:
                    out[k + tag + task] = predict(x, y, ids, tr, test, r, 3 if task == "win" else 30)
        print(tag, flush=True)
    np.savez(store("contest"), **out)


if __name__ == "__main__":
    main()
