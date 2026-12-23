"""Learn prices on nested predictions. Never train the stacker on global OOF rows."""

import numpy as np
from crocoiteeuclaselapisisolate16 import m, terms
from crocoiteeuclasepearlflow16 import COUNT
from crocoiteeuclasepearlsoft16 import FILE as BANK
from crocoiteeuclasepearlsoft16 import forecasts
from crocoiteeuclasequartzinner16 import FILE as INNER
from crocoiteeuclasequartzinner16 import OUT, SPLITS, load

FILE = OUT / "crocoiteeuclasequartzprice-local.npz"


def transform(x):
    raw = x[:, :24].reshape(-1, 6, 4).astype(float)
    p = x[:, 24:]
    u = raw[:, 2, 0]
    other = raw[:, 3:, 0].sum(1)
    cap = np.where((u > 0) & (other > 0), np.minimum(p[:, 0], u + other), u)
    shift = 0.75 * (cap - u)
    mix = raw.copy()
    mix[:, 2] *= (1 + shift / u.clip(1e-80))[:, None]
    mix[:, 3:] *= (1 - shift / other.clip(1e-80))[:, None, None]
    np.testing.assert_allclose(mix[:, :, 0].sum(1), 1, atol=1e-6)
    return raw, mix, p


def designs(x):
    raw, mix, p = transform(x)
    signed = raw[:, :, 1].sum(1)
    total = raw[:, :, 2].sum(1)
    delta = mix[:, :, 1].sum(1)
    volume = mix[:, :, 2].sum(1)
    multi = mix[:, 2:, 1].sum(1)
    repeat = mix[:, 3, 1]
    first = mix[:, 1, 1]
    baseline = np.c_[signed, total]
    base = np.c_[delta, volume]
    return dict(
        direct=base[:, :0],
        simple=baseline,
        mix=base,
        margin=delta[:, None],
        multi=np.c_[base, multi],
        repeat=np.c_[base, repeat],
        isolated=np.c_[base, first],
        other=np.c_[base, multi - repeat],
        split=np.c_[base, multi, repeat],
        response=np.c_[base, mix[:, 2:4, 0]],
        sequence=np.c_[base, p],
        all=np.c_[base, mix[:, 1:, 1], mix[:, 2:, 0], p],
        change=np.c_[baseline, delta - signed, volume - total],
    )


def main():
    b, _, _, _ = load()
    y = b["win"]
    size = b["alive"].reshape(-1, 2, 5).sum(-1)
    lost = b["y"].any(2).reshape(-1, 2, 5).sum(-1)
    time = b["state"][:, 0]
    truth = terms(size, lost, time, "count")
    query = terms(size[:, None], np.minimum(COUNT, size[:, None]), time[:, None], "count")
    out = {}
    with np.load(INNER) as a, np.load(BANK) as f:
        for split in SPLITS:
            key = split + "_"
            train = a[split]
            outer = a[key + "outer"]
            test = designs(outer)
            k = key + "step"
            pmf = dict(forecasts(f[k], f[k + "_order"]))["mix"][0][:, :36]
            np.testing.assert_allclose((pmf[:, :, None] * query).sum(1), test["multi"], atol=1e-8)
            pred = {name: np.full(len(y), np.nan) for name in [*test, "integrated", "expected"]}
            for j, (tr, te) in enumerate(zip(b[key + "tr"], b[key + "te"], strict=True)):
                xx, st = m.transform(b["state"], tr)
                hold = st(b["state"][te])
                fit = designs(train[j, tr].astype(float))
                for name, v in fit.items():
                    beta = m.logistic(np.c_[xx, 4 * v], y[tr], penalty=120)
                    pred[name][te] = m.expit(np.c_[hold, 4 * test[name][te]] @ beta)
                coef = m.logistic(np.c_[xx, 4 * truth[tr]], y[tr], penalty=120)
                offset = hold @ coef[:-3]
                pred["integrated"][te] = (pmf[te] * m.expit(offset[:, None] + query[te] @ (4 * coef[-3:]))).sum(1)
                pred["expected"][te] = m.expit(offset + test["multi"][te] @ (4 * coef[-3:]))
            for name, v in pred.items():
                assert np.isfinite(v).all()
                out[key + name] = v
            print(split, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
