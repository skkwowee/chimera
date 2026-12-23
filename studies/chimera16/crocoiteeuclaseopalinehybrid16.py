"""Propagate retrained rates through a separate second-kill reply correction."""

import numpy as np
from crocoiteeuclaseopalinechain16 import SPLITS, compile_model, inputs, path, previous, propagate, settings
from crocoiteeuclaseopalineorder16 import integrate

MODES = ("base", "common", "both", "margin", "gradient", "return", "adjust", "context", "sham", "old", "fire", "other")


def main():
    b = inputs()
    call = compile_model()
    cover = settings()["cover"][0] - 1
    wrong = settings()["wrong"][0] - 1
    from crocoiteeuclasenovadata16 import FILE as DATA

    with np.load(DATA) as f:
        old = f["old"][..., 6]
        fire = f["full"][..., 6]
        peer = f["peer"][..., 6]
    config = dict(
        base=("base", 1, 1, 1),
        common=("base", 1, 1.1, 1.1),
        both=("base", 1.5, 1.075, 1.1),
        margin=("margin", 1, 1, 1),
        gradient=("gradient", 1, 1, 1),
        return0=("gradient", 1.5, 1, 1),
        adjust=("gradient", 1.35, 1.025, 1.025),
        context=("gradient", 1.35 + 0.65 * cover, 1, 1),
        sham=("gradient", 1.35 + 0.65 * wrong, 1, 1),
        old=("gradient", 1.35 + 0.65 * old, 1, 1),
        fire=("gradient", 1.35 + 0.65 * fire, 1, 1),
        other=("gradient", 1.35 + 0.65 * peer, 1, 1),
    )
    config["return"] = config.pop("return0")
    out = {}
    with (
        np.load(previous("base")) as a,
        np.load(path("gradient")) as g,
        np.load(path("margin")) as m,
        np.load(path("chain")) as check,
    ):
        for split in SPLITS:
            k = split + "_"
            for name in MODES:
                key, gain, first, second = config[name]
                x = dict(base=a, gradient=g, margin=m)[key][split]
                p, pmf = propagate(call, b, x, gain, first, second, second)
                law = integrate(x, initial=first, later=second, trade=gain)
                np.testing.assert_allclose(pmf[:, [0, 6, 1]], law[:, -1, :3], atol=2e-7)
                if name in ("base", "common", "both"):
                    ref = dict(base="base", common="up", both="simple")[name]
                    np.testing.assert_allclose(np.c_[p, pmf], check[k + ref], atol=2e-7)
                out[k + name] = np.c_[p, pmf]
                out[k + name + "_order"] = law
                print(split, name)
    np.savez(path("hybrid"), **out)


if __name__ == "__main__":
    main()
