"""Match the feature clock on both sides of each tactical update. Keep ties in alert evaluation."""

import numpy as np
from crocoiteeuclasereednet16 import rotate
from crocoiteeuclasereedscore16 import adjust, baseline, next_death, old
from crocoiteeuclasetalcnet16 import PANELS, SPLITS, TAGS, cache, load, local, path


def stages(f, rate, split, h, m, live):
    _, prior = baseline(rate, h)
    exposure = (np.clip(h + m - 1 - 32 * np.arange(4), 0, 32) - np.clip(h - 32 * np.arange(4), 0, 32)) / 32
    early = next_death(rate * exposure, np.full(len(rate), 128))
    late = (prior - early).clip(0, 1) / (1 - early.sum(1, keepdims=True)).clip(1e-10)

    def update(stage, tag, w=0.5):
        k = f"{split}_{h}_{m}_{stage}_"
        return adjust(early if stage == "early" else late, f[k + str(h) + "_" + tag], f[k + "0_" + tag], w)

    e = update("early", "dosemotion")
    l = update("late", "dosemotion")
    rot = rotate(live)

    def scramble(p, q):
        # Transfer slot log risk changes to another teammate.
        change = np.log(p.clip(1e-12) / q.clip(1e-12))
        raw = q * np.exp(change[np.arange(len(rot))[:, None], rot])
        return raw * p.sum(1, keepdims=True) / raw.sum(1, keepdims=True).clip(1e-15)

    yield "prior", early, late
    for tag in TAGS:
        yield tag, update("early", tag), update("late", tag)
    yield "gate", e, late
    yield "tail", early, l
    yield "soft", e, update("late", "dosemotion", 0.25)
    yield "hard", update("early", "dosemotion", 0.75), l
    yield "wrong", scramble(e, early), scramble(l, late)
    yield "mix", e, (l + late) / 2
    yield "slow", e, update("late", "response")
    yield "fast", update("early", "response"), l


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    out = {}
    with np.load(cache("net")) as f, np.load(old("gradient")) as g, np.load(local("net")) as previous:
        from crocoiteeuclasesabletime16 import stages as original

        for split in SPLITS:
            for h, m in PANELS:
                rate = g[split] * 1.025
                keep = a[str(h) + "_valid"]
                k = f"{split}_{h}_{m}_"
                for tag, e, l in stages(f, rate, split, h, m, a["live"]):
                    late = l * (1 - e.sum(1, keepdims=True))
                    assert np.isfinite(e + late).all() and ((e + late).sum(1) <= 1 + 1e-7).all()
                    assert not (e + late)[~a["live"]].any()
                    if tag == "prior":
                        np.testing.assert_allclose(e + late, baseline(rate, h)[1], atol=1e-8)
                    out[k + tag] = np.stack([e, late], 1).astype("f")
                # Sable used tie exclusions. Compare only on ordered cases.
                _, _, first, last = original(previous, rate, split, h, m)
                out[k + "sable"] = np.stack([first, last], 1).astype("f")
                print(k, keep.sum(), (keep & ~a["ok"]).sum())
    np.savez(cache("forecast"), **out)


if __name__ == "__main__":
    main()
