import collections
import json
import re
from pathlib import Path
from urllib.request import urlopen

rev = "94405b3cb7107293555141bce9b02a3f7b988809"
out = Path("outputs/chimera10")


def get(name, url):
    p = out / name
    if not p.exists():
        p.write_bytes(urlopen(url, timeout=45).read())
    return p.read_text()


meta = json.loads(
    get("meta.json", f"https://huggingface.co/api/datasets/skkwowee/chimera-cs2/revision/{rev}?blobs=true")
)
assert meta["sha"] == rev
files = {x["rfilename"]: x["lfs"] for x in meta["siblings"] if x.get("lfs")}
m = [
    json.loads(s)
    for s in get(
        "manifest.jsonl", f"https://huggingface.co/datasets/skkwowee/chimera-cs2/resolve/{rev}/processed_manifest.jsonl"
    ).splitlines()
]
owner = collections.Counter(f for x in m for f in x["demo_files"])
ids = set()
hashes = set()
for s in ["010", "011"]:
    for r in json.loads(Path("../experiments/chimera-action-" + s + "/sampling.json").read_text())["samples"]:
        ids.add(str(r["match_id"]))
        hashes.add(r["sha256"])
for p in ["outputs/chimera07/prior/c2/split.json", "data/processed/tick_sequences/split_manifest_v2.json"]:
    ids.update(json.loads(Path(p).read_text())["matches"])
prior = Path("outputs/chimera07/prior")
for r in json.loads((prior / "c3/outputs/scores.json").read_text())["source_info"] + json.loads(
    (prior / "stage2/ancient/manifest.json").read_text()
):
    ids.add(str(r["match"]))
    hashes.add(r["sha"])
blocked = {x["event"] for x in m if str(x["match_id"]) in ids}
print(len(m), len(files), len(ids), blocked)
pool = []
for x in m:
    e = x["event"]
    if (
        e in blocked
        or re.search("Cologne Major 2026|Pro League Season 23|Budapest|StarSeries", e)
        or not re.search("202[456]|Season (19|20|21|22)$|Playground", e)
    ):
        continue
    ff = x["demo_files"]
    if not ff or any(owner[f] != 1 or f not in files or files[f]["sha256"] in hashes for f in ff):
        continue
    if sum(files[f]["size"] for f in ff) != x["bytes_total"] or len(ff) != sum(
        map(int, re.findall("[0-9]+", x["score"] or ""))
    ):
        continue
    if any(
        not re.fullmatch(r"demos/(?:" + str(x["match_id"]) + r"/)?[\w-]+-m" + str(i) + r"-[\w]+\.dem", f)
        for i, f in enumerate(ff, 1)
    ):
        continue
    pool.append(dict(event=e, series=x["match_id"], maps=[dict(path=f, **files[f]) for f in ff]))
    print(e, x["match_id"], len(ff), round(x["bytes_total"] / 1e9, 2), ff[0])

selected = [2389664, 2389279, 2385966, 2382614, 2382689, 2381917, 2378916, 2378459]
cohort = [r for r in pool if r["series"] in selected]
assert len(set(r["event"] for r in cohort)) == len(selected) == len(cohort)
blobs = [f["sha256"] for r in cohort for f in r["maps"]]
assert len(blobs) == len(set(blobs))
lock = Path(__file__).with_name("series.json")
data = json.dumps(dict(revision=rev, cohort=cohort), indent=2, ensure_ascii=False) + "\n"
if lock.exists():
    assert lock.read_text() == data
else:
    lock.write_text(data)
