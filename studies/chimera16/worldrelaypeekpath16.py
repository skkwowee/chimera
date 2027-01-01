"""Score first damage after projected brief exposures at fixed offline call budgets."""

from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldrelaypeekbrake16 import history_frames, movement
from worldrelaypeekrange16 import damage
from worldrelaypeekstop16 import OUT, feasible, projected_features, run


def projections(d, i, j, z):
    past = history_frames(d)[0][:, :4]
    x = past[:, 3]
    raw, recent, *_ = movement(past)
    peer = rotate(x[:, :, 5] > 0)
    moves = dict(raw=raw, freeze=feasible(d, x, raw))
    for name, v in [("path", recent), ("swap", recent[np.arange(len(d))[:, None], peer]), ("reverse", -recent)]:
        for t in (4, 8, 12, 16):
            moves[name + str(t)] = v * (t / 16)
    features = projected_features(d, i, j, z, x, list(moves), np.stack(list(moves.values()), 1))
    result = {k: features[k] for k in ["base", "raw", "freeze"]}
    result["end"] = features["path16"]
    for name in ["path", "swap", "reverse"]:
        samples = np.stack([features[name + str(t)][:, :, -6:-2] for t in (4, 8, 12, 16)], 0)
        opened = samples[:, :, :, ::2].astype(bool)

        def design(weight):
            extra = np.stack(
                [weight[:, :, 0], weight[:, :, 0] * z[:, :, 5], weight[:, :, 1], weight[:, :, 1] * z[:, :, 6]], 2
            )
            return np.concatenate([z[:, :, :-2], extra, z[:, :, -2:]], 2)

        result[name] = design(opened.any(0))
        if name == "path":
            np.testing.assert_allclose(design(opened[-1]), result["end"])
            result["duration"] = design(opened.mean(0).astype(z.dtype))
            result["early"] = design(
                (opened * np.array([1, 0.75, 0.5, 0.25])[:, None, None, None]).max(0).astype(z.dtype)
            )
            print("interior only directed openings", np.sum(opened[:-1, :, :, 0].any(0) & ~opened[-1, :, :, 0]))
    return result


class Calls:
    def __init__(self):
        self.rows = []
        self.end = {}
        self.timing = None

    def __call__(self, d, i, j, split, key, pred, hit):
        if self.timing is None:
            target, lead, tied = damage(d, i, j, timing=True)
            np.testing.assert_array_equal(target, hit)
            self.timing = lead, tied
        lead, tied = self.timing
        pair = pred[:, :40].argmax(1)
        score = pred[np.arange(len(d)), pair]
        correct = pair == hit
        for budget in [50, 175]:
            chosen = np.argsort(-score, kind="stable")[:budget]
            calls = set(zip(chosen, pair[chosen]))
            if key == "end":
                self.end[split, budget] = calls
            novel = calls - self.end.get((split, budget), calls)
            ok = chosen[correct[chosen]]
            self.rows.append(
                dict(
                    split=split,
                    model=key,
                    budget=budget,
                    correct=len(ok),
                    wrong_pair=np.sum((hit[chosen] < 40) & ~correct[chosen]),
                    none=sum(lead[chosen] == 0),
                    ties=sum(tied[chosen]),
                    unmatched=sum((hit[chosen] == 40) & (lead[chosen] > 0) & ~tied[chosen]),
                    mean_probability=score[chosen].mean(),
                    precision=len(ok) / budget,
                    recall=len(ok) / sum(hit < 40),
                    median_lead_ms=np.median(lead[ok]) * 1000 / 64,
                    timely=sum(lead[ok] >= 16),
                    new_vs_end=len(novel) if (split, budget) in self.end else -1,
                    new_false=sum(hit[r] != k for r, k in novel) if (split, budget) in self.end else -1,
                )
            )


if __name__ == "__main__":
    calls = Calls()
    run(
        projections,
        [
            ("path", "end"),
            ("path", "base"),
            ("path", "swap"),
            ("path", "reverse"),
            ("duration", "end"),
            ("early", "end"),
        ],
        "worldrelaypeekpath16_scores.csv",
        calls,
    )
    scores = pd.read_csv(OUT / "worldrelaypeekpath16_scores.csv")
    prior = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekbrake16_scores.csv")
    np.testing.assert_allclose(
        scores.query("model=='path' and ref=='end'").baseline,
        prior.query("model=='recent' and ref=='base'").brier,
        atol=1e-7,
    )
    table = pd.DataFrame(calls.rows)
    assert (table[["correct", "wrong_pair", "none", "ties", "unmatched"]].sum(axis=1) == table.budget).all()
    print(table.query("split=='series' and budget==175").to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekpath16_calls.csv", index=False, float_format="%.7f")
