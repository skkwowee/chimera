import hashlib
import json
import sys
import time
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

lock = json.loads(Path(__file__).with_name("series.json").read_text())
root = Path("outputs/chimera10")


def valid(p, f):
    if not p.exists() or p.stat().st_size != f["size"]:
        return False
    with p.open("rb") as stream:
        if stream.read(8) != b"PBDEMS2\0":
            return False
        stream.seek(0)
        return hashlib.file_digest(stream, "sha256").hexdigest() == f["sha256"]


if __name__ == "__main__":
    failed = []

    for r in lock["cohort"]:
        for f in r["maps"]:
            p = root / f["path"]
            p.parent.mkdir(parents=True, exist_ok=True)
            part = p.with_suffix(".part")
            if valid(p, f):
                continue
            url = (
                "https://huggingface.co/datasets/skkwowee/chimera-cs2/resolve/"
                + lock["revision"]
                + "/"
                + quote(f["path"])
            )
            for attempt in range(3):
                try:
                    print("fetch", p, attempt, flush=True)
                    with (
                        urlopen(
                            url + ("?download=true&t=" + str(int(time.time())) if attempt else ""), timeout=60
                        ) as src,
                        part.open("wb") as dst,
                    ):
                        while chunk := src.read(2**20):
                            dst.write(chunk)
                            if dst.tell() > f["size"]:
                                raise ValueError("size")
                    if not valid(part, f):
                        raise ValueError("integrity")
                    part.replace(p)
                    print("verified", p, flush=True)
                    break
                except Exception as ex:
                    print(type(ex).__name__, getattr(ex, "code", ""), flush=True)
                    time.sleep(3)
            else:
                failed.append(f["path"])
    print("failed", failed)
    sys.exit(bool(failed))
