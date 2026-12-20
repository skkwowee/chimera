"""Offline pre-injury backup cue, development only.

Player has not fired for one second. Nearest living teammate within 600
fires at lag 0..31 after silence at lag 32..63 vs no fire for one second.
Neither loses HP over this second. Use own and team state only. Exact
teammate weapon_fire is replay evidence, not verified player perception.
A player-facing prompt would need a directly observed or confirmed cue.
First qualifying alert per player-round, separate controls matched across
rounds without replacement. Future opposing HP damage in either direction
at +1..320 ticks is label only. Shared means both contact the same opponent
in that interval, not necessarily the target of prior shots.
"""

import numpy as np
import pandas as pd
from coachbackup16 import signals
from history16 import OUT, development, load_forecasts
from scipy.spatial import cKDTree


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, i, j, rules = signals(h)
    fire = np.load(OUT / "fireclock-local.npz")["counts"] > 0
    keep = rules["near"] & ~fire[r, 2, j] & (h[r, -3, j, 5] == h[r, -1, j, 5])
    r, i, j = r[keep], i[keep], j[keep]
    fired = fire[r, 3, j]
    assert not fire[r, -2:, i].any() and (h[r, -3, i, 5] == h[r, -1, i, 5]).all()

    def motion(slot):
        return np.linalg.norm(h[r, -1, slot, :2] - h[r, -3, slot, :2], axis=1)

    slots = np.arange(10)
    live = (h[r, -1, :, 5] > 0) & (slots // 5 == i[:, None] // 5)
    other = live & (slots != j[:, None]) & (slots != i[:, None])
    z = pd.DataFrame(
        dict(
            fired=fired,
            slot=i,
            split=np.where(r < n, "scored", "extra"),
            side=i // 5,
            rd=d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r],
            map=d["map"].to_numpy()[r],
            plant=h[r, -1, i, 13] > 0,
            time=d.seconds.to_numpy()[r],
            gap=np.linalg.norm(h[r, -1, i, :3] - h[r, -1, j, :3], axis=1),
            hp=h[r, -1, i, 5],
            ally_hp=h[r, -1, j, 5],
            motion=motion(i),
            ally_motion=motion(j),
            others=(fire[r, -2:].any(1) & other).any(1),
            count=live.sum(1),
        )
    )
    alerts = z[z.fired].sort_values("time").drop_duplicates(["rd", "slot"])
    # Future labels are isolated from the alert and matching table.
    damage = np.load(OUT / "outcomes-local.npz")["damage"]
    assert damage.max() <= 320
    t = np.where(damage > 0, damage, 999)
    contact = np.minimum(t[r, i], t[r, :, i])
    partner = np.minimum(t[r, j], t[r, :, j])
    onset = contact.min(1)
    shared_time = np.where(partner <= 320, contact, 999).min(1)
    rows = []

    def record(mode, arm, ix):
        for split in ["pooled", "scored", "extra"]:
            p = ix if split == "pooled" else ix[z.loc[ix, "split"].to_numpy() == split]
            lead = onset[p]
            hit = lead <= 320
            shared = shared_time[p] <= 320
            rows.append(
                dict(
                    mode=mode,
                    arm=arm,
                    split=split,
                    players=len(p),
                    rounds=z.loc[p, "rd"].nunique(),
                    contacts=hit.sum(),
                    rate=hit.mean(),
                    lead_1_to_5=((lead >= 64) & hit).sum(),
                    lead_2_to_5=((lead >= 128) & hit).sum(),
                    median_lead=np.median(lead[hit]) / 64 if hit.any() else np.nan,
                    shared=shared.sum(),
                    shared_rate=shared.mean(),
                    shared_1_to_5=(shared & (lead >= 64)).sum(),
                    median_lead_to_shared=np.median(shared_time[p][shared]) / 64 if shared.any() else np.nan,
                    shared_contact_1_to_5=(shared & (shared_time[p] >= 64)).sum(),
                    ally_contact=(partner[p].min(1) <= 320).sum(),
                    **z.loc[p, ["time", "gap", "hp", "ally_hp", "motion", "ally_motion"]].mean().to_dict(),
                )
            )

    record("raw", "fire", alerts.index.to_numpy())
    cols = ["time", "gap", "hp", "ally_hp", "motion", "ally_motion", "count"]
    scale = [20, 150, 25, 25, 60, 90, 1]
    for mode in ["matched", "isolated", "close"]:
        data = pd.concat([alerts, z[~z.fired]])
        if mode == "isolated":
            data = data[~data.others]
        if mode == "close":
            data = data[data.gap <= 300]
        pairs = []
        used = set()
        for _, g in data.groupby(["map", "side", "split", "plant"]):
            a = g[g.fired]
            b = g[~g.fired]
            if a.empty or b.empty:
                continue
            left = a[cols].to_numpy() / scale
            right = b[cols].to_numpy() / scale
            links = cKDTree(left).sparse_distance_matrix(cKDTree(right), 1, p=np.inf, output_type="ndarray")
            u, v = links["i"], links["j"]
            valid = a.rd.to_numpy()[u] != b.rd.to_numpy()[v]
            u, v = u[valid], v[valid]
            for k in np.argsort(((left[u] - right[v]) ** 2).sum(1)):
                s, c = a.index[u[k]], b.index[v[k]]
                key = (z.at[c, "rd"], z.at[c, "slot"])
                if s not in used and key not in used:
                    pairs.append((s, c))
                    used.update([s, key])
        for arm, ix in zip(["fire", "silent"], np.array(pairs).T, strict=True):
            record(mode, arm, ix)
    out = pd.DataFrame(rows)
    assert (out.shared <= out.contacts).all() and (out.contacts <= out.players).all()
    for _, v in out.groupby(["mode", "arm"]):
        counts = v.set_index("split")[["players", "contacts", "shared", "lead_1_to_5", "shared_contact_1_to_5"]]
        np.testing.assert_array_equal(counts.loc["pooled"], counts.loc["scored"] + counts.loc["extra"])
    out.to_csv(OUT / "backupshot.csv", index=False, float_format="%.6f")
    print(out.iloc[:, :14].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
