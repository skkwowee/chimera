"""Test earlier aim projections conditional on an observed fresh shot."""

import numpy as np
import pandas as pd
from worldrelaypeekshotaccuracy16 import OUT, features, logistic, sample


def run(d, lead, rows):
    designs = features(d, True)
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.str.split(r"-m[0-9]+-", regex=True).str[0].str.split("-vs-")
    assert (teams.str.len() == 2).all()
    pair = teams.map(lambda v: "|".join(sorted(v))).to_numpy()
    size = s.max() + 1
    draws = np.random.default_rng(16).integers(size, size=(3000, size))
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))

        for task, y in [("candidate", d.hit.to_numpy(copy=True)), ("any", d.anyhit.to_numpy(copy=True))]:
            losses = {}
            for model, z in designs.items():
                p = logistic(z[:, None, :], y[:, None], masks)[:, 0]
                loss = (p - y) ** 2
                losses[model] = loss
                top = np.argsort(-p)[:500]
                for ref in ["base", "combined"] if model == "forward" else ["base"]:
                    if ref not in losses:
                        continue
                    delta = loss - losses[ref]
                    boot = np.bincount(s, delta, minlength=size)[draws].sum(1) / np.bincount(s, minlength=size)[
                        draws
                    ].sum(1)
                    rows.append(
                        dict(
                            lead=lead,
                            split=name,
                            task=task,
                            model=model,
                            ref=ref,
                            brier=loss.mean(),
                            logloss=-np.log(np.where(y, p, 1 - p)).mean(),
                            delta=delta.mean(),
                            lo=np.quantile(boot, 0.025),
                            hi=np.quantile(boot, 0.975),
                            forecast=p[top].mean(),
                            correct=y[top].sum(),
                            false_calls=500 - y[top].sum(),
                            coverage=y[top].sum() / y.sum(),
                        )
                    )
            # Contrasts with controls trained after the forward model.
            for ref in ["reverse", "frozen"]:
                delta = losses["forward"] - losses[ref]
                boot = np.bincount(s, delta, minlength=size)[draws].sum(1) / np.bincount(s, minlength=size)[draws].sum(
                    1
                )
                original = next(x for x in reversed(rows) if x["model"] == "forward")
                rows.append(
                    dict(
                        original, ref=ref, delta=delta.mean(), lo=np.quantile(boot, 0.025), hi=np.quantile(boot, 0.975)
                    )
                )


def main():
    frames = {lead: sample(motion=True, lead=lead).set_index("shot_id") for lead in (1, 8, 16)}
    ids = frames[1].index.intersection(frames[8].index).intersection(frames[16].index)
    rows = []
    counts = []
    for lead, frame in frames.items():
        d = frame.loc[ids].reset_index(drop=True)
        now = frames[1].loc[ids].reset_index(drop=True)
        np.testing.assert_array_equal(d.anyhit, now.anyhit)
        switch = d.candidate != now.candidate
        counts.append(
            dict(
                lead=lead,
                n=len(d),
                any_hit=d.anyhit.sum(),
                candidate_hit=d.hit.sum(),
                changed=switch.sum(),
                changed_hit=(switch & d.anyhit).sum(),
            )
        )
        run(d, lead, rows)
    for suffix, items in [("counts", counts), ("scores", rows)]:
        table = pd.DataFrame(items)
        table.to_csv(OUT / f"worldrelaypeekshotlead16_{suffix}.csv", index=False)
        if suffix == "scores":
            table = table.query("model=='forward' and (ref=='base' or split=='series')")
        print(table.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
