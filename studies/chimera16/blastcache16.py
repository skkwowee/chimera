"""Cache HE detonations locally for the development and extra series only."""

import numpy as np
from history16 import OUT, development
from smokerays16 import DemoParser, sources


def main():
    d = development()[0]
    names = set(d.series.astype(str) + "/" + d.demo)
    cache = OUT / "blast_local"
    cache.mkdir(exist_ok=True)
    done = set()
    for path, name in sources():
        if name not in names:
            continue
        assert name not in done
        file = cache / (name.replace("/", "_") + ".npy")
        if not file.exists():
            frame = DemoParser(str(path)).parse_event("hegrenade_detonate")
            z = frame[["tick", "x", "y", "z"]].to_numpy(float) if len(frame) else np.empty((0, 4))
            assert np.isfinite(z).all()
            np.save(file, z)
        done.add(name)
        print(len(done), len(names), len(np.load(file)), flush=True)
    assert done == names


if __name__ == "__main__":
    main()
