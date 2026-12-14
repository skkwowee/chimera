"""Check whether transfer gains persist in the full forecast with team exclusions."""

from itertools import combinations

import numpy as np
import pandas as pd
from candidate15 import construct
from checkroles15 import contrasts
from integrate15 import summary
from mapscene15 import MODES
from roster15 import evaluate
from sixscene15 import change, update
from swing15 import DEST, load_forecasts, weights


def main():
    d, y, m = load_forecasts()
    ref = m["candidate"]
    base = construct(ref)["both"]
    valid = y < 3
    models = {}
    people = {}
    for k in MODES:
        prefix, tag = ("fineplayer", "partial") if k == "full" else ("localfine", k)
        q = np.load(DEST / f"{prefix}-{tag}.npy")
        assert q.shape == (6, len(y), 3)
        np.testing.assert_allclose(q.sum(2), 1, atol=1e-5)
        models[k] = q[:, :, [0, 2]].sum(2)
        people[k] = np.load(DEST / f"{prefix}-players-{tag}.npy")
    for key, a, b in [
        ("newmix", "full", "shortxyz"),
        ("history", "xyz", "shortxyz"),
        ("coordinates", "full", "xyz"),
        ("time", "full", "short"),
    ]:
        models[key] = np.concatenate((models[a], models[b]))
    models["all"] = np.concatenate([models[k] for k in MODES])
    out = {k: update(base, v) for k, v in models.items()}
    endpoint = pd.concat(
        [summary(d, y, {**ref, "endpoint": out["full"]}, p).assign(recipe=k) for k, p in out.items() if k != "full"],
        ignore_index=True,
    )
    change_table = contrasts(
        d[valid], (y[valid] != 1).astype(int), {k: change(p)[valid] for k, p in out.items()}, "full"
    )
    expected = pd.read_csv(DEST / "equal_endpoint.csv").query("block=='six' and recipe=='partial'").candidate.item()
    np.testing.assert_allclose(endpoint.control, expected, rtol=0, atol=1e-7)
    w = weights(d)
    rows = []
    for k in MODES:
        if k == "full":
            continue
        for subset in combinations(range(6), 3):
            q = np.where(np.isin(np.arange(6), subset)[:, None], models[k], models["full"])
            loss = w @ np.square(update(base, q) - np.eye(5)[y]).sum(1)
            rows.append(dict(recipe=k, indices="".join(map(str, subset)), brier=loss, gain=expected - loss))
    equal = pd.DataFrame(rows)
    roster = evaluate(people)
    for key, df in [("endpoint", endpoint), ("change", change_table), ("equal", equal), ("roster", roster)]:
        df.to_csv(DEST / f"localfine_{key}.csv", index=False)
    print(endpoint[["recipe", "candidate", "gain", "lower", "upper", "improved"]].round(6).to_string(index=False))
    print(equal.groupby("recipe").gain.agg(["min", "mean", "max"]).round(6))
    print(roster.query("task=='all' and subset=='all'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
