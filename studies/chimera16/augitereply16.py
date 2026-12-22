"""Augite. Does a finisher die after the first exchange closes?

Keep each initial kill's 96-tick gun injury horizon. For each gun
victim, forecast the true finisher and whether the finisher stays
alive for another 96 ticks, dies by the initial deadline, or dies
later within the reply window. All windows end with the round.
A later death can use any weapon or cause. Do not count deaths
by the original deadline again when representing a later loss.

Use the Plain encoder and 960-step schedule. Joint normalizes all
86 paths. Split divides the predicted finisher death logit by
a conditional early versus late distribution. Both marginalize
all first sources, with fractional credit for ties. Compare stale
items, movement, teammate histories and muted cue features in Split.
Development only. Keep all individual probabilities local.
"""

import time
from hashlib import sha256

import numpy as np
from augitescale16 import (
    BATCH,
    CACHE,
    SEEDS,
    Race,
    batches,
    check,
    inputs,
    pack,
    predict,
    setup,
    targets,
    tensor,
    torch,
)
from crocidolitefinish16 import F

FILE = CACHE / "augitereply-paths-local.npz"
MAIN = ("split", "joint")
TEST = ("wrong", "borrow", "mute", "stale")
STEPS = 960


def truth(z):
    v, lag, reply = targets(z)
    path = v[:, :, 10:60].reshape(-1, 10, 5, 5, 2)
    later = (reply > 96 - z["age"][:, None, None]) & (reply <= lag + 96) & (lag < 999)
    extra = path[..., 1] * later[:, :, None, :]
    out = np.stack([path[..., 0], path[..., 1] - extra, extra], 4)
    y = np.concatenate([v[:, :, :10], out.reshape(-1, 10, 75), v[:, :, 60:]], 2)
    q = collect(y)
    np.testing.assert_allclose(q[:, :, :31], pack(v), atol=1e-6)
    np.testing.assert_allclose(q[:, :, 31:], later, atol=1e-6)
    return y.astype("f")


def collect(v):
    p = v[:, :, 10:85].reshape(-1, 10, 5, 5, 3)
    route = np.stack([p[..., 0], p[..., 1] + p[..., 2]], 4)
    early = np.concatenate([v[:, :, :10], route.reshape(-1, 10, 50), v[:, :, 85:]], 2)
    return np.concatenate([pack(early), p[..., 2].sum(2)], 2)


class Reply(Race):
    def forward(self, x, live, mask):
        n, t = x.shape[:2]
        h = F.dropout(F.silu(x.flatten(1, 3) @ self.w + self.bias), 0.14, self.training)
        v = (h @ self.out).view(n, t, 5, 5, 2, 12)
        z = torch.cat([v[:, :, :, :, 1], v[:, :, :, :, 0].transpose(2, 3)], 2)
        raw = (z[..., 0] - 3.8).masked_fill(~live, -90.0)
        scores = raw[..., None] + z[..., 1:4] + self.base
        if self.key == "joint":
            reply = z[..., 6:8] - 2.393147
        else:
            when = F.pad(z[..., 7:8], (1, 0)).log_softmax(-1)
            reply = (z[..., 6:7] - 1.7) + when
        reply = F.pad(reply, (1, 0))
        to = z[..., 4].masked_fill(~live, -90.0)
        route = to[..., None, :] + self.same * (3.5 + z[..., 5])[..., None, :]
        path = scores[..., 2, None, None] + route[..., None] - 3.5 + reply.unsqueeze(3)
        p = F.pad(torch.cat([scores[..., :2].flatten(3), path.flatten(3)], 3), (0, 1)).log_softmax(-1)
        return p, None


def fit(x, live, y, tr, te, seed, key):
    torch.manual_seed(seed)
    net = Reply(len(tr), x.shape[-1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.22, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    for step, h in enumerate(batches(tr, seed, STEPS).unbind(1)):
        opt.zero_grad(set_to_none=True)
        l, _ = net(x[h], live[h], None)
        loss = -(l * y[h]).sum()
        (loss / BATCH).backward()
        opt.step()
        if step >= STEPS // 2:
            with torch.no_grad():
                for a, p in zip(avg, net.parameters(), strict=True):
                    a.add_(p)
    with torch.no_grad():
        for a, p in zip(avg, net.parameters(), strict=True):
            p.copy_(a / (STEPS // 2))
        return predict(net, x, live, live, te)


def run():
    start = time.monotonic()
    z, b, kit, _, mask, splits, m, save = setup()
    y = truth(z)
    actual = collect(y[m])
    print("later", actual[:, :, 31:].sum(), "all falls", actual[:, :, 11:20:2].sum(), flush=True)
    y = tensor(y)
    live = tensor(mask)
    digest = sha256()
    for key in MAIN + TEST:
        use = key if key in TEST else "flat"
        if key == "stale":
            from aegirinerace16 import augment, extras, grid

            x = tensor(np.concatenate([grid(z, b, "flat", extras(z, b)), augment(z, b, key, kit)], 3))
        else:
            x = inputs(z, b, kit, use)
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            v = torch.stack([fit(x, live, y, tr, te & m[None], seed, key) for seed in SEEDS]).mean(0).cpu().numpy()
            q = collect(v)
            check(q, mask[m])
            assert (q[:, :, 31:] <= q[:, :, 11:20:2] + 1e-6).all()
            save[s + "_" + key] = q
            digest.update(q.tobytes())
            cost = (q - actual) ** 2
            print(
                s,
                key,
                round(time.monotonic() - start, 2),
                cost[:, :, :21].sum((1, 2)).mean(),
                cost[:, :, 31:].sum((1, 2)).mean(),
                flush=True,
            )
        del x
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
