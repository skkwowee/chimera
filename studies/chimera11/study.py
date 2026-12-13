"""Run the frozen predictors with separate storage for the 2024 cohort."""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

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
            start = part.stat().st_size if part.exists() and i == 0 else 0
            if start >= f["size"]:
                start = 0
            req = Request(url + ("?download=true&t=" + str(int(time.time())) if i else ""))
            if start:
                req.add_header("Range", f"bytes={start}-")
            with urlopen(req, timeout=90) as src:
                resume = src.status == 206 and start > 0
                if resume and not src.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                    raise ValueError("unexpected byte range")
                with part.open("ab" if resume else "wb") as out:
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
        import runpy

        import contrasts
        import evaluate
        import extract
        import replay

        extract.build()
        evaluate.main()
        runpy.run_path(str(HERE.parent / "chimera10" / "verify.py"), run_name="__main__")
        contrasts.run()
        replay.main()
    else:
        raise SystemExit("usage: study.py [fetch]")
