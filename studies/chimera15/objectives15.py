"""Collect objective location observations from only the development and extra replay lists."""

import json
import os
from pathlib import Path

os.environ["RAYON_NUM_THREADS"] = "2"
import numpy as np
import pandas as pd
from demoparser2 import DemoParser

HERE = Path(__file__).resolve().parent
OUT = Path("outputs/chimera15")


def sources():
    for version in ("chimera10", "chimera11"):
        for series in json.loads((HERE.parent / version / "series.json").read_text())["cohort"]:
            for entry in series["maps"]:
                yield Path("outputs") / version / entry["path"], str(series["series"]) + "/" + Path(entry["path"]).stem
    blobs = Path.home() / ".cache/huggingface/hub/datasets--skkwowee--chimera-cs2/blobs"
    for entry in json.loads((HERE.parent / "chimera12" / "extra.json").read_text()):
        yield blobs / entry["sha256"], str(entry["series"]) + "/" + Path(entry["path"]).stem


def main():
    dev = pd.concat([pd.read_csv(Path("outputs/chimera12") / s / "rows.csv") for s in (".", "extra")])
    names = set(dev.series.astype(str) + "/" + dev.demo)
    rows = []
    done = set()
    for path, name in sources():
        if name not in names:
            continue
        assert name not in done
        data = DemoParser(str(path)).parse_event("bomb_planted", player=["X", "Y", "Z"])
        obs = data[["site", "user_X", "user_Y", "user_Z"]].dropna().copy()
        assert np.isfinite(obs.to_numpy()).all()
        rows.append(obs.assign(demo=name))
        done.add(name)
        print(len(done), len(names), len(obs), flush=True)
    assert done == names
    pd.concat(rows, ignore_index=True).to_csv(OUT / "objective_local.csv", index=False)


if __name__ == "__main__":
    main()
