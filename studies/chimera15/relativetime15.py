"""Cross timing supervision with omission of absolute player coordinates."""

from ablate15 import transform
from repeatscene15 import SEEDS as FRESH
from scene15 import SEEDS, main
from timing15 import Timing, setup


def relative(inputs, mode):
    return transform(inputs, "xyz")


if __name__ == "__main__":
    main(
        "relativetime",
        ("both", "teamtime"),
        (*SEEDS, *FRESH),
        extra=setup(),
        factory=Timing,
        map_transform=relative,
        exclude_maps=False,
        save_players=True,
    )
