"""Route, kit and timing controls for first gun kill, defuse attempt and T victory."""

import numpy as np
from crocoiteeuclaserelaycontrol16 import enhance
from crocoiteeuclaserelayexchange16 import designs
from crocoiteeuclaserelayweight16 import SPLITS, panel, predict
from crocoiteeuclasespurfield16 import relay, store


def read(tag, fn=store):
    with np.load(fn(tag)) as a:
        return dict(a)


def main():
    b, z, d, q, base, keep, site, plant = panel()
    n = read("grid", relay)
    f = read("roster", relay)
    src = q[n["i"]]

    a = read("data")
    valid = a["state"] < 5
    event = a["kill"] > 0
    trade = a["trade"] > 0
    y = b["win"][src]

    access = read("access")
    cue = dict(designs(read("pair", relay), n, f))["cue"]
    h = enhance(n, f)
    x = np.c_[f["static"], h]
    inputs = dict(base=x, move=np.c_[f["access"], h], cue=np.c_[cue, h])
    for tag in ["route", "line", "clock", "lag", "wrong"]:
        inputs[tag] = np.c_[x, access[tag]]
    inputs["rich"] = np.c_[inputs["cue"], access["route"]]
    out = {}
    for tag, x in inputs.items():
        for split in SPLITS:
            k = split + "_"
            tr = b[k + "tr"][:, src] & valid
            te = b[k + "te"][:, src].argmax(0)
            for task, target in dict(win=y, tap=a["tap"] <= 320, kill=event, trade=trade).items():
                out[k + task + tag] = predict(x, target, tr, te, 100)
        print(tag)
    np.savez(store("direct"), **out)


if __name__ == "__main__":
    main()
