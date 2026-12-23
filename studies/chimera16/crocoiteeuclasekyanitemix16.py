"""Cross-fitted hazard substitution at every live link, before competing deaths."""

import numpy as np
from crocoiteeuclasekyaniteshot16 import DATA, OUT, SPLITS, compile_process, predict
from crocoiteeuclasekyaniteshot16 import FILE as SHOT
from crocoiteeuclasekyaniteturn16 import FILE as TURN

FILE = OUT / "crocoiteeuclasekyanitemix-local.npz"
PAIRS = dict(
    clock=("shot", "zero"),
    selector=("zero", "shot"),
    stepclock=("step", "zero"),
    wrongclock=("wrong", "zero"),
    targetclock=("target", "zero"),
    gunclock=("gun", "zero"),
    turnid=("shot", "turn"),
    moveid=("shot", "move"),
    cueid=("shot", "weight"),
)
MODES = tuple(PAIRS)


def combine(clock, choice):
    t = clock.astype(float).sum(2, keepdims=True)
    v = choice.astype(float)
    y = v * t / v.sum(2, keepdims=True).clip(min=1e-35)
    np.testing.assert_allclose(y.sum(2, keepdims=True), t, atol=1e-12)
    return y


def main():
    call = compile_process()
    with np.load(DATA) as b, np.load(SHOT) as a, np.load(TURN) as f:
        live = b["alive"]
        killer = b["killer"]
        out = {}
        for split in SPLITS:
            key = split + "_"

            def read(m, key=key):
                k = key + m + "_rate"
                return (a if k in a else f)[k]

            for mode, (freq, who) in PAIRS.items():
                v = combine(read(freq), read(who))
                assert not v[~b["mask"]].any()
                out[key + mode] = predict(call, v, live, killer)
                print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
