"""Compare the timing of cross-player attention and aggregation of recurrent states."""

from functools import partial

import torch
from sequence15 import Change, run


class Temporal(Change):
    def __init__(self, *args, mode):
        super().__init__(*args)
        self.mode = mode

    def attend(self, z, live):
        # Ignore empty frames by making one dummy key visible and zeroing the output.
        valid = live.clone()
        valid[:, 0] |= ~live.any(1)
        update = self.exchange(z, z, z, key_padding_mask=~valid, need_weights=False)[0]
        return (z + update) * live.unsqueeze(-1)

    def forward(self, c, x, alive):
        batch = len(c)
        x = x[:, -self.frames :]
        live = x[..., 14] > 0
        h = self.embed(x.transpose(1, 2).flatten(0, 1))
        if self.mode in ("early", "shared"):
            raw = h.view(batch, 10, self.frames, 64).transpose(1, 2).reshape(-1, 10, 64)
            h = self.attend(raw, live.reshape(-1, 10)).view(batch, self.frames, 10, 64).transpose(1, 2).flatten(0, 1)
        states, last = self.history(h)
        z = last[0].reshape(batch, 10, 64)
        if self.mode == "mean":
            z = (z + states.mean(1).reshape(batch, 10, 64)) / 2
        elif self.mode == "recent":
            z = (z + states[:, -5:].mean(1).reshape(batch, 10, 64)) / 2
        elif self.mode == "trend":
            z = z + 0.5 * (z - states[:, -5].reshape(batch, 10, 64))
        if self.mode != "early":
            z = self.attend(z, alive.bool())
        return self.readout(c, z, alive.bool())


MODES = ["recent", "mean", "trend", "early", "shared"]


def check():
    torch.manual_seed(2)
    c = torch.randn(5, 55)
    x = torch.randn(5, 17, 10, 76)
    x[..., 14] = 1
    x[:, 0, :, 14] = 0
    x[:, -4:, 3, 14] = 0
    alive = x[:, -1, :, 14] > 0
    order = [1, 2, 3, 4, 0, 6, 7, 8, 9, 5]
    reference = Change(76, 55, 17, True).eval()
    with torch.no_grad():
        for mode in ["late", *MODES]:
            model = Temporal(76, 55, 17, True, mode=mode).eval()
            model.load_state_dict(reference.state_dict())
            y = model(c, x, alive)
            if mode == "late":
                torch.testing.assert_close(y, reference(c, x, alive))
            torch.testing.assert_close(y, model(c, x[:, :, order], alive[:, order]))
            assert torch.isfinite(y).all()
    print("Temporal controls passed", flush=True)


if __name__ == "__main__":
    check()
    run(
        [(17, True, 1, m) for m in MODES],
        seeds=(315, 415, 515),
        prefix="time",
        table="time",
        factories={m: partial(Temporal, mode=m) for m in MODES},
    )
