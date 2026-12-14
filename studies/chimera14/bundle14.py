"""Make a deterministic local source and aggregate archive from a committed Git tree."""

import hashlib
import json
import subprocess
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[2]
EXTRA = {
    "studies/chimera10/acquire.py",
    "studies/chimera10/extract.py",
    "studies/chimera10/series.json",
    "studies/chimera11/study.py",
    "studies/chimera11/series.json",
    "studies/chimera12/extra.json",
    "studies/chimera13/geometry.json",
    "studies/chimera14/confirmation.json",
    "studies/chimera14/final_lock.json",
}


def include(name):
    p = PurePosixPath(name)
    if name in EXTRA:
        return True
    if str(p.parent) in {"studies/chimera12", "studies/chimera13", "studies/chimera14"}:
        return p.suffix in {".py", ".md"}
    if str(p.parent) == "studies/chimera14/development":
        return p.suffix in {".csv", ".json"}
    if str(p.parent) == "studies/chimera14/confirmation":
        return p.name in {"summary.csv", "series.csv", "omit_team.csv", "run.json", "bins.csv", "reliability.csv"}
    return False


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def main():
    rev = git("rev-parse", "HEAD").decode().strip()
    names = sorted(k for k in git("ls-tree", "-r", "--name-only", rev, "studies").decode().splitlines() if include(k))
    assert set(names) >= EXTRA - {"studies/chimera14/final_lock.json"}
    files = {k: git("show", rev + ":" + k) for k in names}
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    lock = "studies/chimera14/final_lock.json"
    if lock in files:
        for k, v in json.loads(files[lock])["sources"].items():
            assert hashes["studies/" + k] == v
    files["manifest.json"] = (
        json.dumps(dict(revision=rev, locked=lock in files, sha256=hashes), indent=2) + "\n"
    ).encode()
    dest = ROOT / "outputs/chimera14" / f"study-{rev[:12]}.zip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with ZipFile(tmp, "w") as z:
        for name, data in files.items():
            z.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(tmp) as z:
        assert z.testzip() is None and set(z.namelist()) == set(files)
        for name, digest in hashes.items():
            assert hashlib.sha256(z.read(name)).hexdigest() == digest
    tmp.replace(dest)
    print(dest, len(files), hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
