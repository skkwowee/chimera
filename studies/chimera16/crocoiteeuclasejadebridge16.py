"""Train a cheap tactical bottleneck entirely inside each outer fold.

Use a ridge forecast of gun death within 2 s, then summarize the projected
deaths by context. Both stages use only outer training rows for fitting.
"""

import numpy as np
import torch
from crocoiteeuclasejadeeval16 import matched
from crocoiteeuclasejaderole16 import ACTION, OUT, SPLITS, gpu, load, m, roles, terms

FILE = OUT / "crocoiteeuclasejadebridge-local.npz"


def tensor(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float64)


def main():
    b, z, _, _ = load()
    feats, proxy = roles(b, z)
    live = b["alive"]
    lost = b["y"].any(2)
    count = terms(live.reshape(-1, 2, 5).sum(2), lost.reshape(-1, 2, 5).sum(2), b["state"][:, 0], "count")
    sign = np.where(np.arange(10) < 5, -1, 1)
    near = feats["near"][:, :, 0]
    match = matched(live, near)
    with np.load(ACTION) as a:
        move = a["base"][:, :, :7]
        cue = a["recent"]
        past = a["past"]
        vision = a["geometry"]
        basic = a["base"][:, :, 10:]
    site = feats["site"]
    local = site * sign[None, :, None]
    core = np.dstack([live, local, basic, vision, proxy, proxy**2])
    raw = dict(
        full=np.dstack([core, move, cue]),
        old=np.dstack([core, move, past]),
        still=core,
        blind=np.dstack([live, local, basic]),
    )
    y = tensor(b["win"])[None, :, None]
    truth = tensor(lost)
    mask = tensor(live)
    out = {}
    for split in SPLITS:
        train = b[split + "_tr"]
        test = b[split + "_te"]
        for a in range(0, len(train), 8):
            tr = train[a : a + 8]
            te = test[a : a + 8]
            st = np.stack([m.transform(b["state"], t)[1](b["state"]) for t in tr])
            state = tensor(st)
            w = tensor(tr[:, :, None])
            values = {}

            def save(key, value, te=te, split=split):
                v = value.cpu().numpy()
                dst = out.setdefault(split + "_" + key, np.zeros((len(live), v.shape[-1])))
                dst[te.any(0)] = v[te][np.argsort(np.where(te)[1])]

            for k, x in raw.items():
                design = tensor(x * live[:, :, None]).flatten(0, 1)
                sw = w.expand(-1, -1, 10).flatten(1)
                mat = design.T @ (design[None] * sw[:, :, None])
                rhs = design.T @ (truth[None].flatten(1) * sw).unsqueeze(-1)
                beta = torch.linalg.solve(mat + 8 * torch.eye(mat.shape[1], device="cuda"), rhs)
                risk = (design @ beta).reshape(len(tr), len(live), 10).clamp(0, 1) * mask
                save("risk_" + k, risk)

                def pool(v, risk=risk):
                    return torch.einsum("bni,nij->bnj", risk, tensor(v))

                values[k] = pool(site)
                if k == "full":
                    values["swap"] = pool(site[np.arange(len(live))[:, None], match])
                    values["mass"] = pool(feats["mass"])
                    values["rich"] = pool(feats["rich"])
                    values["kit"] = pool(feats["kit"])
                    swing = (risk * tensor(sign)).sum(2, keepdim=True)
                    values["margin"] = swing
                    values["both"] = torch.cat([swing, values[k]], 2)
                    values["fixed"] = tensor(np.einsum("ij,ijk->ik", proxy, site))[None].expand(len(tr), -1, -1)
            for key, v in values.items():
                for kind in ("direct", "price"):
                    fields = [state, 8 * v]
                    if kind == "price":
                        fields.append(4 * tensor(count)[None].expand(len(tr), -1, -1))
                    x = torch.cat(fields, 2)
                    beta = gpu(x, y, w)
                    j = state.shape[2] + v.shape[2]
                    intercept = (x[:, :, :j] * beta[:, None, :j]).sum(2, keepdim=True)
                    save(kind + "_" + key, torch.cat([intercept, 4 * beta[:, None, j:].expand(-1, len(live), -1)], 2))
        print(split, torch.cuda.max_memory_allocated())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
