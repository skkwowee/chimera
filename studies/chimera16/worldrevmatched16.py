"""Matched neural pair encoders for winner and next kill. Development only."""

from functools import partial

import numpy as np
import torch
from torch.nn import functional as F
from worldrevaccess16 import build, main
from worldrevenge16 import fit


def prepare(d, now, past, age, live, k, u, i, j, full, *, updated, audit=None, side_test=False):
    same = live & (np.arange(10) // 5 == k[:, None] // 5)
    res = updated[:, :, [5, 7]] / np.array([100, 5000])
    total = np.column_stack([(res * s[:, :, None]).sum(1) for s in (same, live & ~same)])
    return build(
        d,
        now,
        past,
        age,
        live,
        k,
        u,
        i,
        j,
        full,
        updated=updated,
        extension=partial(compare, total, audit=audit, side_test=side_test),
    )


def compare(
    total,
    z,
    split,
    masks,
    ids,
    full,
    u,
    slot,
    first,
    labels,
    truth,
    lag,
    y,
    design,
    p,
    report,
    calls,
    *,
    audit=None,
    side_test=False,
):
    x = design.copy()
    x[:, [4, 5, 7, 8]] = total
    n = len(y)
    ix = np.arange(n)
    late = (truth == 1) & (lag >= 32)
    branch = np.where(late, 4, truth)
    count = np.bincount(u)
    width = count.max()
    col = np.arange(len(u)) - (count.cumsum() - count)[u]
    valid = np.zeros((n, 2 * width + 1), bool)
    valid[u, col] = True
    valid[u, width + col] = labels[u, slot] == 1
    valid[:, -1] = True
    role = np.zeros_like(valid, int)
    role[u, col] = labels[u, slot]
    role[u, width + col] = 4
    target = np.full(n, 2 * width)
    match = slot == first[u]
    target[u[match]] = col[match] + width * late[u[match]]
    assert valid[ix, target].all()
    np.testing.assert_array_equal(role[ix, target], branch)

    def gpu(v):
        return torch.as_tensor(v, device="cuda")

    data = np.zeros((n, width, z.shape[1]), np.float32)
    data[u, col] = z
    edges = gpu(data.reshape(n * width, -1))
    state = gpu(x.astype("f"))
    mark = gpu(valid)
    roles = gpu(np.eye(5, dtype="f")[role])
    win = gpu(y.astype("f"))
    target_id = gpu(target)
    truth_code = gpu(np.eye(5, dtype="f")[branch])
    names = ["direct", "aux", "integrated"]
    if side_test:
        assert audit is None
        names += ["side_aux", "side_full", "pair_tied", "side_tied"]
    m = len(names)
    side_map = np.array([0, 1, 1, 2, 1])
    side_mask = gpu((side_map[role] == side_map[branch, None]) & valid)
    assert side_mask[ix, target_id].all()
    out = np.zeros((n, m, 6))
    buffer = np.zeros((3, n, 2, 5))
    hidden = 12
    for start in range(0, len(masks), 4):
        batch = masks[start : start + 4]
        size = len(batch) * m
        train = gpu(np.stack([tr for tr, te in batch]).astype("f")).repeat_interleave(m, dim=0)
        train = train / train.sum(1, keepdim=True)
        mode = torch.arange(size, device="cuda") % m
        integrate = (mode == 2) | (mode >= 4)
        coarse = (mode == 3) | (mode == 4) | (mode == 6)
        tied = (mode >= 5)[:, None, None]
        for seed in (16, 17, 18):
            torch.manual_seed(seed)

            def param(d, h, scale, size=size):
                return torch.nn.Parameter((torch.randn(1, d, h, device="cuda") * scale).expand(size, -1, -1).clone())

            a = param(z.shape[1], hidden, 0.15)
            b = param(hidden, 2, 0.08)
            offset = param(1, 2, 0)
            offset.data.fill_(-4)
            c = param(x.shape[1] + 2 * hidden, 1, 0.04)
            effect = param(1, 5, 0)
            opt = torch.optim.AdamW([a, b, c, offset, effect], lr=0.025, weight_decay=0.05)

            def forward(a=a, b=b, c=c, offset=offset, effect=effect, size=size, tied=tied):
                h = F.silu(edges @ a)
                pairs = (h @ b + offset).reshape(size, n, width, 2)
                logits = torch.cat([pairs[:, :, :, 0], pairs[:, :, :, 1], pairs.new_zeros(size, n, 1)], 2).masked_fill(
                    ~mark, -1e6
                )
                h = h.reshape(size, n, width, hidden)
                mask = mark[:, :width, None]
                avg = (h * mask).sum(2) / mask.sum(1)
                peak = h.masked_fill(~mask, -1e6).amax(2)
                base = (torch.cat([state.expand(size, -1, -1), avg, peak], 2) @ c).squeeze(-1)
                eff = torch.where(tied, effect[:, :, [0, 1, 1, 3, 1]], effect)
                return base, logits.log_softmax(-1), eff * gpu(np.array([0, 1, 1, 1, 1], dtype="f"))

            for _ in range(48):
                base, logp, eff = forward()
                realized = (truth_code * eff).sum(2)
                cost = F.binary_cross_entropy_with_logits(
                    base + integrate[:, None] * realized, win.expand_as(base), reduction="none"
                )
                event = logp[:, ix, target_id]
                if side_test:
                    grouped = logp.masked_fill(~side_mask, -1e6).logsumexp(-1)
                    event = torch.where(coarse[:, None], grouped, event)
                loss = cost - 0.5 * (mode != 0)[:, None] * event
                opt.zero_grad()
                (loss * train).sum().backward()
                opt.step()
            with torch.no_grad():
                base, logp, eff = forward()
                mass = (logp.exp().unsqueeze(-1) * roles).sum(2)
                pred = (mass * (base[:, :, None] + eff).sigmoid()).sum(2)
                torch.testing.assert_close(pred[~integrate], base[~integrate].sigmoid())
                result = torch.cat([pred[:, :, None], mass], 2).reshape(len(batch), m, n, 6).cpu().numpy()
                for j, (_, te) in enumerate(batch):
                    if audit is not None:
                        row = 3 * j + 2
                        buffer[seed - 16, te, 0] = mass[row, te].cpu().numpy()
                        buffer[seed - 16, te, 1] = (base[row, te, None] + eff[row]).sigmoid().cpu().numpy()
                    out[te] += result[j].transpose(1, 0, 2)[te] / 3
        print(split, start, flush=True)
    np.testing.assert_allclose(out[:, :, 1:].sum(2), 1, atol=1e-6)
    result = {name: out[:, i, 0] for i, name in enumerate(names)}
    result["ridge"] = fit(x, y, None, ids, masks=masks)
    if audit is not None:
        return audit(buffer, x, y, branch, ids, masks, split, result, report, calls)
    pairs = [
        ("integrated", "direct"),
        ("integrated", "aux"),
        ("aux", "direct"),
        ("direct", "ridge"),
        ("integrated", "ridge"),
    ]
    if side_test:
        pairs += [
            ("side_aux", "direct"),
            ("side_aux", "aux"),
            ("side_full", "integrated"),
            ("pair_tied", "integrated"),
            ("side_tied", "integrated"),
            ("side_tied", "side_full"),
            ("side_tied", "pair_tied"),
            ("side_tied", "side_aux"),
            ("side_tied", "direct"),
        ]
    for a, b in pairs:
        report("winner", a, b, (result[a] - y) ** 2, (result[b] - y) ** 2)
    err = out[:, :, 1:] - np.eye(5)[branch, None]
    loss = (err**2).sum(2)
    report("event", "integrated", "aux", loss[:, 2], loss[:, 1])
    if side_test:
        side_loss = ((err @ np.eye(3)[side_map]) ** 2).sum(2)
        for a, b in pairs:
            if b in ("direct", "ridge"):
                continue
            report("side", a, b, side_loss[:, names.index(a)], side_loss[:, names.index(b)])
    for name, prob in result.items():
        confidence = np.maximum(prob, 1 - prob)
        for cutoff in [0.5, 0.75]:
            sel = confidence >= cutoff
            correct = ((prob >= 0.5) == y) & sel
            calls.append(
                dict(
                    split=split,
                    model=name,
                    cutoff=cutoff,
                    n=sel.sum(),
                    correct=correct.sum(),
                    expected=confidence[sel].sum(),
                    errors=sel.sum() - correct.sum(),
                    brier=((prob[sel] - y[sel]) ** 2).mean(),
                )
            )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--side-test", action="store_true")
    side_test = parser.parse_args().side_test
    main(
        prepare=partial(prepare, side_test=side_test),
        quarter=True,
        prefix="worldrevside16" if side_test else "worldrevmatched16",
    )
