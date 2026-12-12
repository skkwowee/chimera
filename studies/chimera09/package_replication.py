"""Package the frozen 23-series experiment and verify it in an isolated directory."""

import hashlib
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

src = Path("studies/chimera09")
out = Path("outputs/chimera09")
files = [
    src / f
    for f in [
        "replication_plan.md",
        "portable_readme.md",
        "temporal.py",
        "report.py",
        "frozen.py",
        "refit.py",
        "replication.py",
        "sensitivity.py",
        "portable_check.py",
        "portable.py",
        "label_audit.py",
        "replication_extract.py",
        "package_replication.py",
        "replicate_readme.md",
    ]
]
files.extend([Path("outputs") / f"chimera0{n}" / name for n in (7, 8) for name in ("history.npy", "windows.csv")])
files.extend([Path("outputs/chimera08") / f for f in ("archive.csv", "archive.npy")])
files.extend(
    [
        out / f
        for f in (
            "rows.csv",
            "events.json",
            "refit.log",
            "label_audit.log",
            "replication.log",
            "sensitivity.log",
            "portable_check.log",
        )
    ]
)
files.extend(sorted((out / "replication").glob("*.*")))
for name in ["heads", "shared"]:
    for pattern in ["960.pt", "npz"]:
        files.extend(sorted(out.glob(f"b*_external_{name}_*.{pattern}")))
for name in ["padded", "motion", "relative", "speed"]:
    for pattern in ["pt", "npz"]:
        files.extend(sorted((out / "motion").glob(f"event_10_{name}_*.{pattern}")))
assert len([f for f in files if f.suffix == ".pt"]) == 90
assert len([f for f in files if f.suffix == ".npz"]) == 90
assert len(set(files)) == len(files)
assert "All 30 checkpoints reproduced exactly" in (out / "refit.log").read_text()
archive = out / "Chimera-09-replication.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(src / "replicate_readme.md", "README.md")
    for f in files:
        z.write(f)
    z.writestr("manifest.sha256", "".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f}\n" for f in files))
with tempfile.TemporaryDirectory() as name, zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    z.extractall(name)
    subprocess.run(["sha256sum", "--quiet", "-c", "manifest.sha256"], cwd=name, check=True)
    for script in ["replication.py", "sensitivity.py", "portable_check.py"]:
        subprocess.run([sys.executable, str(src / script)], cwd=name, check=True)
    for f in ["results.csv", "all.csv", "sensitivity.csv", "deployed.csv"]:
        path = out / "replication" / f
        assert path.read_bytes() == (Path(name) / path).read_bytes()
    subprocess.run(
        [sys.executable, str(out / "portable/portable.py"), str(out / "portable/example.npz")], cwd=name, check=True
    )
print("Isolated replay passed", archive, archive.stat().st_size)
