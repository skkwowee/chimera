"""Check matched action feedback effects and player discrimination separately."""

import numpy as np
import pandas as pd
from binding15 import MODES
from compare15 import data, evaluate
from context15 import compare
from history15 import blend
from swing15 import DEST


def main():
    from features14 import ROOT
    from player_pool14 import score

    compare("binding", 6)
    frame, y, base, valid = data()
    forecasts = {name: blend(f"binding-17-1-1-{name}", valid, base) for name in MODES}
    rows = []
    for ref, variants in [
        ("off", ["direct", "team", "detach", "latent", "equal"]),
        ("direct", ["detach", "team", "latent"]),
    ]:
        rows.append(evaluate(frame, y, forecasts[ref], {k: forecasts[k] for k in variants}).assign(control=ref))
    paired = pd.concat(rows, ignore_index=True)
    print(paired[["recipe", "control", "gain", "lower", "upper", "improved"]].round(6).to_string(index=False))
    paired.to_csv(DEST / "feedback.csv", index=False)
    labels = np.load(ROOT / "behavior.npy")[valid]
    h = np.load(ROOT / "history.npy", mmap_mode="r")[valid, -1]
    details = []
    for j, action in enumerate(["move", "turn", "area", "crouch", "walk"]):
        target = labels[:, :, j]
        filters = {"all": np.ones_like(target, dtype=bool)}
        if j in (3, 4):
            filters["inactive"] = h[:, :, 11] <= 0.5 if j == 3 else h[:, :, 10] <= 0
        for group, mask in filters.items():
            y_obs = np.where(mask, target, -1)
            results = {}
            for name, (_, scale) in MODES.items():
                if scale == 0:
                    continue
                p = np.load(DEST / f"bindingplayers-{name}.npy")[valid, :, j]
                assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
                results[name] = score(frame, y_obs, p)
            for name, res in results.items():
                gain = results["off"].brier - res.brier
                details.append(
                    dict(
                        action=action,
                        group=group,
                        model=name,
                        brier=res.brier.mean(),
                        concordance=res.con.mean(),
                        gain=gain.mean(),
                        improved=int((gain > 0).sum()),
                    )
                )
    result = pd.DataFrame(details)
    assert len(result) == 35
    result.to_csv(DEST / "feedback_players.csv", index=False)
    print(result.query("group=='inactive'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
