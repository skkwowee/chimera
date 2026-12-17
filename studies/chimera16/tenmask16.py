"""Evaluate every subset of player sequences on the first quiet ten-player visits."""

import sys

import numpy as np
import torch
from adapter16 import ROOT, coordinate14, joint14
from history16 import OUT, development, folds, load_forecasts, windows


def first_visits(dev, h):
    quiet = windows(dev, h)[1]["quiet"]
    ix = dev[quiet].sort_values("seconds").drop_duplicates(["series", "demo", "round"]).index.to_numpy()
    assert len(ix) == 571 and (h[ix, -5:, :, 5] > 0).all()
    return np.sort(ix)


@torch.no_grad()
def coalitions(model, c, x, alive):
    assert alive.all()
    flags = (torch.arange(1024, device=x.device)[:, None] >> torch.arange(10, device=x.device)) & 1
    out = []
    for sl in torch.arange(len(c), device=x.device).split(8):
        n = len(sl)
        sl = sl[torch.arange(8, device=x.device) % n]
        v = x[sl]
        # Preserve the last snapshot, including all its trailing summaries.
        z = torch.where(flags[:, None, None, :, None].bool(), v[None], v[None, :, -1:])
        pieces = []
        for chunk in z.split(64):
            k = len(chunk)
            logits = model(c[sl].repeat(k, 1), chunk.flatten(0, 1), alive[sl].repeat(k, 1))[0]
            pieces.append(logits[:, 0].sigmoid().reshape(k, 8))
        out.append(torch.cat(pieces).T[:n])
    return torch.cat(out).cpu().numpy()


class HistoryDrop(joint14.Joint):
    """Train on partial sequences to reduce the mismatch at explanation time."""

    def forward(self, c, x, alive):
        if self.training:
            # Use an independent stream so minibatch and network dropout stay matched.
            if not hasattr(self, "stream"):
                self.stream = torch.Generator(device=x.device).manual_seed(torch.initial_seed() + 10000)
            drop = torch.rand((len(x), 1, 10, 1), device=x.device, generator=self.stream) < 0.25
            x = torch.where(drop, x[:, -1:], x)
        return super().forward(c, x, alive)


def run(test, maps, drop=False):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = "cpu" if test else "cuda"
    d, h, r, y = development()
    dev, _, _ = load_forecasts()
    idx = first_visits(dev, h)
    acts = np.concatenate([np.load(p / "behavior.npy") for p in [ROOT, ROOT / "extra"]])
    c, x, live = coordinate14.no_map(d.assign(win=-1), h, r, device)
    x = x[:, -5:].contiguous()
    out = np.full((3, len(idx), 1024), np.nan, np.float32)
    for fold, name, tr, te in folds(d, maps):
        te = te[np.isin(te, idx)]
        if not len(te):
            continue
        if test:
            tr, te = tr[:512], te[:2]
        train = d.assign(win=-1)
        train.loc[tr, "win"] = d.win.iloc[tr]
        labels = np.full(len(d), -1, np.int64)
        actions = np.full(acts.shape, -1, np.int8)
        labels[tr], actions[tr] = y[tr], acts[tr]
        targets = joint14.training_targets(train, labels, actions, device)
        a, b = [torch.tensor(ix.copy(), device=device) for ix in (tr, te)]
        assert all((v[b] < 0).all() for v in targets[:3])
        mu, sd = joint14.scale(c, a)
        ctx = ((c[b] - mu) / sd).clamp(-6, 6)
        fitted = []

        def capture(*args, models=fitted, **kwargs):
            m = (HistoryDrop if drop else joint14.Joint)(*args, **kwargs)
            models.append(m)
            return m

        for s, seed in enumerate(joint14.SEEDS):
            fitted.clear()
            torch.set_float32_matmul_precision("high")
            joint14.fit(
                seed=seed,
                tr=a,
                te=b,
                features=(c, x, live),
                targets=targets,
                stages=(1 if test else 5,),
                model_factory=capture,
                **coordinate14.RECIPES["noMapPool"],
            )
            model = fitted[0]
            assert not model.training
            torch.set_float32_matmul_precision("highest")
            q = coalitions(model, ctx, x[b], live[b])
            with torch.no_grad():
                for mask in (0, 341, 1023):
                    v = x[b].clone()
                    for k in range(10):
                        if not mask & (1 << k):
                            v[:, :, k] = x[b, -1:, k]
                    pad = torch.arange(512, device=device) % len(b)
                    ref = model(ctx[pad], v[pad], live[b][pad])[0][: len(b), 0].sigmoid().cpu().numpy()
                    np.testing.assert_allclose(q[:, mask], ref, atol=3e-6)
            out[s, np.searchsorted(idx, te)] = q
            if test:
                print("Verified empty, alternating and full subsets", q.shape)
                return
        print(fold, name, len(te), flush=True)
    assert np.isfinite(out).all()
    split = "maps" if maps else "teams"
    profile = "tendrop" if drop else "tenmask"
    np.savez(OUT / f"{profile}-{split}-local.npz", ix=idx, p=out)


if __name__ == "__main__":
    run("--test" in sys.argv, "--maps" in sys.argv, "--drop" in sys.argv)
