"""Test which derived player features transfer across maps with one input frame."""

from ablate15 import transform
from transfer15 import main


def mask(inputs, name):
    return transform(transform(inputs, "xyz"), name)


if __name__ == "__main__":
    main(
        {k: (1, True) for k in ("trailing", "social", "relations", "engineered", "prior")},
        prefix="mapfeatures",
        transform=mask,
    )
