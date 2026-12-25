"""Joint and detached supervision of blocked helper damage and round outcome. Development only."""

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from torch.nn.functional import binary_cross_entropy_with_logits as bce
from worldbroad16 import OUT, compare, fit
from worldreopen16 import main as run


def ensemble(x, context, labels, weights, fold, mode, all_folds=False):
    def gpu(z):
        return torch.as_tensor(z, device="cuda", dtype=torch.float32)

    w = gpu(weights)
    w = w / w.sum(1, keepdim=True)
    y = gpu(labels)

    def norm(data):
        z = gpu(data)
        mean = w @ z
        sd = (w @ z.square() - mean.square()).clamp_min(0.0025).sqrt()
        return ((z[None] - mean[:, None]) / sd[:, None]).clamp(-5, 5)

    z = norm(x)
    ctx = norm(context)
    out = []
    for seed in [43, 73, 97]:
        torch.manual_seed(seed)

        def param(a, b, scale):
            return torch.nn.Parameter((torch.randn(1, a, b, device="cuda") * scale).repeat(len(w), 1, 1))

        hidden = param(z.shape[2], 16, 0.16)
        bias = param(1, 16, 0)
        head = param(16, 2, 0.1)
        aux = param(16, y.shape[1] - 2, 0.1)
        state = param(ctx.shape[2], 1, 0.03)
        prior = torch.logit((w @ y).clamp(0.005, 0.995))[:, None]
        offset = param(1, y.shape[1], 0)
        opt = torch.optim.AdamW([hidden, bias, head, aux, state, offset], lr=0.025, weight_decay=0.05)

        def forward(z=z, hidden=hidden, bias=bias, head=head, state=state, aux=aux, offset=offset, prior=prior):
            latent = torch.tanh(z @ hidden + bias)
            main = latent @ head
            other = (latent.detach() if mode in ["detach", "ridge_detach"] else latent) @ aux
            raw = torch.cat([main[:, :, :1], main[:, :, 1:] + ctx @ state, other], 2)
            return raw + prior + offset

        for _ in range(65):
            raw = forward()
            loss = (w[:, :, None] * bce(raw, y[None].expand_as(raw), reduction="none")).sum((0, 1))
            objective = loss[:2].sum()
            if mode != "direct":
                objective = objective + 0.2 * loss[2:].sum()
            if mode.startswith("ridge"):
                objective = objective + 0.015 * sum(param.square().sum() for param in [hidden, head, aux, state])
            opt.zero_grad()
            objective.backward()
            opt.step()
        with torch.no_grad():
            if all_folds:
                out.append(forward().sigmoid().cpu().numpy())
                continue
            out.append(forward().sigmoid()[gpu(fold).long(), torch.arange(len(x), device="cuda")].cpu().numpy())
    return np.mean(out, axis=0).astype(float)


def main():
    rows = []
    calls = []

    def joint(line, aimed, blocked, later, designs, survived, trade, fire_h, fire_k, helper, opener):
        y = later <= 128
        focus = aimed[:, 3:7]
        aux = np.c_[
            line[:, 3:7].any(1), focus.any(1), (focus[:, 1:] & focus[:, :-1]).any(1), survived, fire_h, fire_k, trade
        ]

        def score(
            split,
            meta,
            g,
            use,
            w,
            fold,
            p,
            rate,
            prob,
            target,
            by_path,
            goal,
            win,
            winner,
            forecast,
            extra,
            context,
            dist,
        ):
            test = use & blocked
            weights = w * blocked
            assert not (weights[fold[test], np.where(test)[0]] > 0).any()
            labels = np.c_[y, win, aux]
            state = np.c_[context, extra[:, 0]]
            results = {}
            for mode in ["direct", "detach", "shared", "peer", "static", "ridge", "ridge_detach"]:
                key = mode if mode in ("peer", "static") else "both"
                x = np.c_[designs[key], helper < 5, opener < 5]
                pred = ensemble(x, state, labels, weights, fold, mode)
                assert np.isfinite(pred).all()
                results[mode] = pred
                print(split, mode, flush=True)
            np.testing.assert_allclose(results["direct"][:, :2], results["detach"][:, :2], atol=1e-5)
            losses = {k: (z - labels) ** 2 for k, z in results.items()}
            compare(
                rows,
                meta,
                g,
                test,
                16,
                "main",
                split,
                {k: z[:, :2] for k, z in losses.items()},
                [("shared", k) for k in ["direct", "detach", "peer", "static"]]
                + [("ridge", "ridge_detach"), ("ridge", "shared")],
                ["damage", "winner"],
            )
            compare(
                rows,
                meta,
                g,
                test,
                16,
                "aux",
                split,
                {k: z[:, 2:] for k, z in losses.items()},
                [("shared", k) for k in ["detach", "peer", "static"]],
                ["line", "aim", "held", "survival", "helper_fire", "killer_fire", "trade"],
            )
            z = designs["both"]
            co = fit(z, y, np.arange(len(y)), weights, True, pen=32)[fold]
            logit = expit((z * co).sum(1))
            ref = np.c_[logit, winner]
            compare(
                rows,
                meta,
                g,
                test,
                16,
                "reference",
                split,
                {
                    "ridge": losses["ridge"][:, :2],
                    "shared": losses["shared"][:, :2],
                    "reference": (ref - labels[:, :2]) ** 2,
                },
                [("shared", "reference"), ("ridge", "reference")],
                ["damage", "winner"],
            )
            for name, z in {**results, "reference": ref}.items():
                for cutoff in [0.1, 0.2, 0.35]:
                    flag = test & (z[:, 0] >= cutoff)
                    good = flag & y
                    times = (later[good] - 16) / 64
                    calls.append(
                        dict(
                            split=split,
                            model=name,
                            threshold=cutoff,
                            reads=test.sum(),
                            events=(y & test).sum(),
                            calls=flag.sum(),
                            expected=z[flag, 0].sum(),
                            hits=good.sum(),
                            errors=(flag & ~good).sum(),
                            median_s=np.median(times) if len(times) else np.nan,
                            second_s=(times >= 1).sum(),
                        )
                    )

        return score

    run(joint=joint)
    pd.DataFrame(rows).to_csv(OUT / "worldjoint16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldjoint16_calls.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
