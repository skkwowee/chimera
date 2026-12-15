"""Check history-only inference and rank the true future among comparable held-out rounds."""

import sys

import pandas as pd
import torch
from checkonset15 import main as players
from checktiming15 import main as team
from jointgain15 import main as joint
from retrieval15 import MODES, Retrieval, check, contrast
from scene15 import Scene
from swing15 import DEST


def verify():
    check()
    x = torch.randn(4, 17, 10, 76)
    c = torch.randn(4, 55)
    live = torch.ones(4, 10, dtype=torch.bool)
    torch.manual_seed(31)
    baseline = Scene("partial").eval()
    reference = baseline(c, x, live)
    torch.manual_seed(31)
    model = Retrieval("retrieve").eval()
    with torch.no_grad():
        for layer in [model.key, model.query]:
            for p in layer.parameters():
                p.fill_(torch.nan)
    torch.testing.assert_close(model(c, x, live), reference)
    a = torch.randn(8, 7)
    b = torch.randn(8, 7)
    y = torch.arange(8) % 3
    mask = torch.ones(8, dtype=torch.bool)
    original = contrast(a, b, mask, y, "sameoutcome")
    b[y == 0] += 50
    torch.testing.assert_close(original[y != 0], contrast(a, b, mask, y, "sameoutcome")[y != 0])
    print("Inference and outcome masking passed")


def ranks():
    raw = pd.read_csv(DEST / "retrieval_ranks.csv")
    keys = ["recipe", "seed", "fold", "group"]
    assert not raw.duplicated(keys).any()
    assert set(raw.recipe) == set(MODES) and set(raw.group) == {"clock", "matched"}
    assert set(raw.seed) == set(range(3)) and set(raw.fold) == set(range(8)) and len(raw) == len(MODES) * 48
    assert raw.groupby(["fold", "group"]).windows.nunique().eq(1).all()
    assert (raw.windows > 0).all() and raw.wins.between(0, raw.windows).all()
    out = raw.groupby(["recipe", "group", "seed"])[["windows", "wins"]].sum().reset_index()
    out["rank"] = out.wins / out.windows
    agg = (
        out.groupby(["recipe", "group"])
        .agg(windows=("windows", "first"), rate=("rank", "mean"), minimum=("rank", "min"), maximum=("rank", "max"))
        .reset_index()
    )
    print(agg.round(5).to_string(index=False))
    agg.to_csv(DEST / "retrieval_audit.csv", index=False)


if __name__ == "__main__":
    verify()
    if "--test" not in sys.argv:
        ranks()
        team("retrieval")
        players("retrieval", MODES)
        joint("retrieval")
