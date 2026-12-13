"""Run the frozen predictors with separate storage for the 2024 cohort."""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "chimera10"))
import acquire

root = Path("outputs/chimera11")
lock = json.loads((HERE / "series.json").read_text())


def fetch(f):
    p = root / f["path"]
    p.parent.mkdir(parents=True, exist_ok=True)
    if acquire.valid(p, f):
        return
    part = p.with_suffix(".part")
    url = "https://huggingface.co/datasets/skkwowee/chimera-cs2/resolve/" + lock["revision"] + "/" + quote(f["path"])
    for i in range(3):
        try:
            print("fetch", p, i, flush=True)
            with (
                urlopen(url + ("?download=true&t=" + str(int(time.time())) if i else ""), timeout=60) as src,
                part.open("wb") as out,
            ):
                while chunk := src.read(2**20):
                    out.write(chunk)
                    if out.tell() > f["size"]:
                        raise ValueError("size")
            if not acquire.valid(part, f):
                raise ValueError("hash or header")
            part.replace(p)
            print("verified", p, flush=True)
            return
        except Exception as error:
            print(p, type(error).__name__, getattr(error, "code", ""), flush=True)
            if i == 2:
                raise
            time.sleep(3)


if __name__ == "__main__":
    if sys.argv[1:] == ["fetch"]:
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(fetch, [f for r in lock["cohort"] for f in r["maps"]]))
    elif not sys.argv[1:]:
        # Bind the reused CLI modules only in this fresh interpreter.
        acquire.lock, acquire.root = lock, root
        import contrasts
        import evaluate
        import extract
        import replay
        import verify

        extract.build()
        evaluate.main()
        verify.main()
        contrasts.run()
        replay.main()
    else:
        raise SystemExit("usage: study.py [fetch]")
