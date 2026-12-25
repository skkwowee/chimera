"""Does sustained aim before the damage window improve conversion forecasts? Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldbroad16 import OUT, compare, fit
from worldreopen16 import main as run


def main():
    rows = []
    calls = []

    def duration(line, aimed, blocked, damage, later, designs):
        n = len(blocked)
        ix = np.arange(n)

        def score(split, meta, g, use, w, fold, *args):
            test = use & blocked
            for cutoff, stamp in [(32, damage), (48, later)]:
                y = stamp <= 128
                assert not (stamp <= cutoff).any()
                seen = line[:, 3 : cutoff // 8 + 1]
                focus = aimed[:, 3 : cutoff // 8 + 1]
                assert not (focus & ~seen).any()
                visible = seen.any(1)
                anyaim = focus.any(1)
                held = (focus[:, 1:] & focus[:, :-1]).any(1)
                long = (seen[:, 1:] & seen[:, :-1]).any(1)
                onset = np.where(visible, seen.argmax(1) + 1, 0)
                states = {
                    "opening": onset,
                    "line": visible.astype(int) + long,
                    "aim": visible.astype(int) + anyaim,
                    "hold": visible.astype(int) + anyaim + held,
                }
                predictions = {}
                metrics = {}
                for name in ["both", "static", "peer", "helper"]:
                    x = designs[name]

                    def binary(label, mask, x=x):
                        co = fit(x, label, ix, w * (blocked & mask), True, pen=32)[fold]
                        return expit((x * co).sum(1))

                    direct = binary(y, blocked)
                    predictions[name + "_direct"] = direct
                    pr_open = binary(visible, blocked)
                    pr_aim = pr_open * binary(anyaim, visible)
                    pr_hold = pr_aim * binary(held, anyaim)
                    metrics[name] = np.c_[(pr_open - visible) ** 2, (pr_aim - anyaim) ** 2, (pr_hold - held) ** 2]
                    for tag, state in states.items():
                        k = int(state.max()) + 1
                        label = np.eye(k)[state]
                        if tag == "hold":
                            q = np.c_[1 - pr_open, pr_open - pr_aim, pr_aim - pr_hold, pr_hold]
                        elif tag == "aim":
                            q = np.c_[1 - pr_open, pr_open - pr_aim, pr_aim]
                        elif tag == "line":
                            pr_long = pr_open * binary(long, visible)
                            q = np.c_[1 - pr_open, pr_open - pr_long, pr_long]
                        else:
                            q = np.zeros_like(label)
                            for z in range(1, k):
                                q[:, z] = (1 - q.sum(1)) * binary(state == z, (state == 0) | (state >= z))
                            q[:, 0] = 1 - q.sum(1)
                        np.testing.assert_allclose(q.sum(1), 1)
                        assert q.min() > -1e-9
                        aug = np.c_[x, label[:, 1:]]
                        co = fit(aug, y, ix, w * blocked, True, pen=32)[fold]
                        eta = (x * co[:, : x.shape[1]]).sum(1)
                        risk = (q * expit(eta[:, None] + np.c_[np.zeros(n), co[:, x.shape[1] :]])).sum(1)
                        predictions[name + "_" + tag] = risk
                losses = {name: ((risk - y) ** 2)[:, None] for name, risk in predictions.items()}
                for name, risk in predictions.items():
                    if not name.startswith("both_"):
                        continue
                    for threshold in [0.1, 0.2, 0.35]:
                        flag = test & (risk >= threshold)
                        ok = flag & y
                        lead = (stamp[ok] - 16) / 64
                        calls.append(
                            dict(
                                split=split,
                                end=cutoff,
                                model=name,
                                threshold=threshold,
                                reads=test.sum(),
                                events=(test & y).sum(),
                                line=(test & visible).sum(),
                                aim=(test & anyaim).sum(),
                                held=(test & held).sum(),
                                line_hits=(test & visible & y).sum(),
                                aim_hits=(test & anyaim & y).sum(),
                                held_hits=(test & held & y).sum(),
                                calls=flag.sum(),
                                hits=ok.sum(),
                                errors=(flag & ~ok).sum(),
                                expected=risk[flag].sum(),
                                median_s=np.median(lead) if len(lead) else np.nan,
                                half_s=(lead >= 0.5).sum(),
                            )
                        )
                tests = (
                    [("both_hold", "both_" + k) for k in ["direct", "opening", "line", "aim"]]
                    + [("both_hold", k + "_hold") for k in ["static", "peer", "helper"]]
                    + [("both_aim", "both_direct"), ("both_opening", "both_direct")]
                )
                compare(rows, meta, g, test, 16, "after" + str(cutoff), split, losses, tests, ["damage"])
                compare(
                    rows,
                    meta,
                    g,
                    test,
                    16,
                    "through" + str(cutoff),
                    split,
                    metrics,
                    [("both", k) for k in ["static", "peer", "helper"]],
                    ["line", "aim", "held"],
                )
            print(split, flush=True)

        return score

    run(duration)
    pd.DataFrame(rows).to_csv(OUT / "worldduration16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldduration16_calls.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
