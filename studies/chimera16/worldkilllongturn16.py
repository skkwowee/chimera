"""Test hidden emission alignment through +32 on surviving fights. Development only."""

from functools import partial

from worldkillorient16 import main, select, trigger, wrap

if __name__ == "__main__":
    main(
        partial(
            trigger, landmark=partial(select, delay=32, extension=wrap, with_middle=True), output="worldkilllongturn16"
        ),
        edges=True,
    )
