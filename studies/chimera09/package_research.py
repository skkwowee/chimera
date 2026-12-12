"""Build a compact archive with core checkpoint replay and all final study tables."""

import hashlib
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

src = Path("studies/chimera09")
out = Path("outputs/chimera09")
archive = out / "Chimera-09-research.zip"
for name in ("history", "graph", "phase", "timing", "motion"):
    assert len(list((out / name).glob("*_scores.csv"))) == 10, name
for name in (
    "history",
    "graph",
    "phase",
    "timing",
    "motion",
    "joint",
    "ridge",
    "linear",
    "matched",
    "transfer",
    "permutation",
):
    assert "complete" in (out / f"{name}.log").read_text().splitlines()[-1]
    assert not (out / f"{name}.err").read_text().strip()
for name in ("graph", "phase", "timing", "history"):
    assert set(pd.read_csv(out / name / "summary.csv").blocks) == {5}
assert len(list((out / "matched").glob("fit_*.csv"))) == 320
files = {p for p in src.iterdir() if p.suffix in {".py", ".md"}}
for cycle in ("chimera07", "chimera08"):
    files.update(Path("outputs") / cycle / name for name in ["windows.csv", "history.npy"])
files.update(Path("outputs/chimera08") / name for name in ("archive.csv", "archive.npy", "crossfit.csv"))
for f in out.rglob("*"):
    if not f.is_file():
        continue
    if f.suffix in {".csv", ".json", ".log", ".md"} and f.stat().st_size:
        files.add(f)
    if f.parent.name in {"replication", "portable", "challenger"}:
        files.add(f)
    if f.name == "contracted.npy" or f.name == "overlap.csv.gz":
        files.add(f)
for arm in ["shared", "heads"]:
    for suffix in ["960.pt", "npz"]:
        files.update(out.glob(f"b*_external_{arm}_*.{suffix}"))
for arm in ["motion", "padded", "speed", "relative"]:
    for suffix in ["pt", "npz"]:
        files.update((out / "motion").glob(f"event_10_{arm}_*.{suffix}"))
assert len([f for f in files if f.suffix == ".pt"]) == 90
names = {str(f): f for f in sorted(files)}
names["README.md"] = src / "reproduce.md"
names["Morning-report.md"] = src / "morning.md"
with tempfile.TemporaryDirectory(dir=out) as stage:
    path = Path(stage) / archive.name
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        hashes = []
        for name, f in names.items():
            data = f.read_bytes()
            z.writestr(name, data)
            hashes.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
        z.writestr("manifest.sha256", "".join(hashes))
    with tempfile.TemporaryDirectory() as cwd, zipfile.ZipFile(path) as z:
        assert not z.testzip()
        z.extractall(cwd)
        subprocess.run(["sha256sum", "--quiet", "-c", "manifest.sha256"], cwd=cwd, check=True)
        for name in ["replication", "sensitivity", "portable_check", "overlap"]:
            subprocess.run([sys.executable, str(src / f"{name}.py")], cwd=cwd, check=True, stdout=subprocess.DEVNULL)
        for name in ["all.csv", "results.csv", "sensitivity.csv", "deployed.csv"]:
            f = out / "replication" / name
            assert f.read_bytes() == (Path(cwd) / f).read_bytes()
    path.replace(archive)
print(len(names), "files verified and frozen replay passed", archive.stat().st_size)
