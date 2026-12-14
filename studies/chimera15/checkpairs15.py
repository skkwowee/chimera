"""Check spatial features and compare them to an equal-width zero control."""

import torch
from compare15 import data, evaluate
from context15 import compare
from history15 import blend
from pairs15 import summarize
from swing15 import DEST


def main():
    torch.manual_seed(1515)
    x = torch.randn(8, 17, 10, 76)
    x[..., 14] = 1
    x[:, :, 4, 14] = 0
    order = [3, 4, 0, 1, 2, 9, 8, 7, 6, 5]
    for span in [1, 4, 8]:
        a = summarize(x, span)
        assert not a[:, :, 4].any()
        torch.testing.assert_close(a[:, :, order], summarize(x[:, :, order], span))
        torch.testing.assert_close(a[:, :10], summarize(x[:, :10], span))
    compare("pairs", 7)
    frame, y, base, valid = data()
    models = {p.stem: blend(p.stem, valid, base) for p in sorted(DEST.glob("pairs-17-1-1-*.npy"))}
    result = evaluate(frame, y, models.pop("pairs-17-1-1-zero_1"), models)
    result.to_csv(DEST / "spacing.csv", index=False)
    print(result[["recipe", "gain", "lower", "upper", "improved"]].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
