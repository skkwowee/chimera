"""Audit centered player contributions and their auxiliary objectives."""

import sys

from additive16 import MODES, PROFILE
from checkhistory16 import main
from checksocial16 import behavior, verify_behavior

if __name__ == "__main__":
    main("--test" in sys.argv, PROFILE, MODES)
    if "--test" not in sys.argv:
        behavior(PROFILE + "events", MODES)
        verify_behavior(PROFILE + "events", MODES)
