"""Package committed development aggregates and source for the selected refit."""

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[2]
DEPS = {
    12: "expand model next_balance score terminal train",
    13: "geometry run",
    14: (
        "activity activity_trees blend calibrate condition coordinate early edges factor features group_trees "
        "hazard history horizon intent joint local_trees occurrence pairnet proper refit relative reliability "
        "report rhythm rhythm_trees roster search shared six social sync_trees teammate topology tune unseen"
    ),
}
REQUIRED = {
    f"studies/chimera{n}/{name}{'14' if n == 14 else ''}.py" for n, names in DEPS.items() for name in names.split()
}
REQUIRED.add("studies/chimera14/development/pool18.json")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def include(name):
    p = PurePosixPath(name)
    return (
        str(p.parent) == "studies/chimera15" and (p.name in {"README.md", "literature.md"} or p.name.endswith("15.py"))
    ) or (str(p.parent) == "studies/chimera15/development" and p.suffix == ".csv")


def main():
    rev = git("rev-parse", "HEAD").decode().strip()
    paths = git("ls-tree", "-r", "--name-only", rev, "studies/chimera15").decode().splitlines()
    files = {name: git("show", rev + ":" + name) for name in sorted(REQUIRED | {p for p in paths if include(p)})}
    assert "studies/chimera15/development/selected.csv" in files
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    files["manifest.json"] = (json.dumps(dict(revision=rev, sha256=hashes), indent=2) + "\n").encode()
    dest = ROOT / "outputs/chimera15" / f"study-{rev[:12]}.zip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        tmp = Path(folder) / "study.zip"
        with ZipFile(tmp, "w") as z:
            for k, v in files.items():
                z.writestr(ZipInfo(k), v, compress_type=ZIP_DEFLATED, compresslevel=9)
        with ZipFile(tmp) as z:
            assert z.testzip() is None and z.namelist() == list(files)
            for name, digest in hashes.items():
                assert hashlib.sha256(z.read(name)).hexdigest() == digest
            z.extractall(folder)
        subprocess.run(
            [sys.executable, "-I", "-c", SMOKE, str(Path(folder) / "studies/chimera15")], cwd=ROOT, check=True
        )
        tmp.replace(dest)
    print(dest, len(files), hashlib.sha256(dest.read_bytes()).hexdigest())


SMOKE = """
import sys
from pathlib import Path
src=Path(sys.argv[1])
sys.path.insert(0,str(src))
from reproduce15 import load_forecasts
from refitfine15 import verify
from reconcile15 import reconcile
from checkdistance15 import main as distance_check
from checklocalfine15 import main as history_check
from coordinate14 import no_map
from search14 import target
from features14 import development
d,y,m=load_forecasts()
assert len(d)==len(y)==12396
assert m["candidate"]["endpoint"].shape==(len(d),5)
for mod in list(sys.modules.values()):
    path=getattr(mod,"__file__",None)
    if path and "/studies/chimera" in path:
        assert Path(path).resolve().is_relative_to(src.parent)
"""

if __name__ == "__main__":
    main()
