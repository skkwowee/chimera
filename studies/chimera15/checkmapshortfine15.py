"""Test map transfer for the fine objective across matched inputs and seed sets."""

import numpy as np
import pandas as pd
from checkroles15 import contrasts
from compare15 import data
from mapscene15 import MODES
from roster15 import evaluate
from swing15 import DEST


def main():
    frame, y, _, valid = data()
    models = {}
    people = {}
    for k in MODES:
        prefix, tag = ("mapfine", "partial") if k == "full" else ("mapshortfine", k)
        fine = np.load(DEST / f"{prefix}-{tag}.npy")
        people[k] = np.load(DEST / f"{prefix}-players-{tag}.npy")
        coarse = np.concatenate([np.load(DEST / f"{p}-{k}.npy") for p in ("mapscene", "mapsceneagain")])
        for name, q in [(k, fine), ("old_" + k, coarse)]:
            assert q.shape == (6, len(valid), 3)
            np.testing.assert_allclose(q.sum(2), 1, atol=1e-5)
            models[name] = q[:, :, [0, 2]].sum(2)[:, valid].mean(0)
    for name, a, b in [
        ("oldmix", "full", "old_shortxyz"),
        ("newmix", "full", "shortxyz"),
        ("history", "xyz", "shortxyz"),
        ("coordinates", "full", "xyz"),
    ]:
        models[name] = (models[a] + models[b]) / 2
    tables = []
    for control in ["old_" + k for k in MODES] + ["full", "shortxyz", "oldmix"]:
        tables.append(contrasts(frame, y, models, control).assign(reference=control))
    result = pd.concat(tables, ignore_index=True)
    old = pd.read_csv(DEST / "mapmix_paired.csv").query("recipe=='all'").brier.item()
    np.testing.assert_allclose(result.query("recipe=='oldmix'").brier, old)
    result.to_csv(DEST / "mapshortfine_paired.csv", index=False)
    roster = evaluate(people)
    roster.to_csv(DEST / "mapshortfine_roster.csv", index=False)
    print(
        result.query("reference=='oldmix'")[["recipe", "brier", "gain", "lower", "upper", "improved"]]
        .round(6)
        .to_string(index=False)
    )
    print(roster.query("task=='all' and subset=='all'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
