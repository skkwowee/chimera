"""Audit centered player contributions and their auxiliary objectives."""

import sys

if "--collective" in sys.argv:
    from collective16 import MODES, PROFILE
elif "--wave" in sys.argv:
    from wave16 import MODES, PROFILE
elif "--dyad" in sys.argv:
    from dyad16 import MODES, PROFILE
elif "--attend" in sys.argv:
    from attend16 import MODES, PROFILE
elif "--onset" in sys.argv:
    from onset16 import MODES, PROFILE
elif "--relay" in sys.argv:
    from relay16 import MODES, PROFILE
elif "--response" in sys.argv:
    from response16 import MODES, PROFILE
elif "--kinetic" in sys.argv:
    from kinetic16 import MODES, PROFILE
elif "--neighbors" in sys.argv:
    from neighbors16 import MODES, PROFILE
elif "--continuation" in sys.argv:
    from continuation16 import MODES, PROFILE
elif "--support" in sys.argv:
    from support16 import MODES, PROFILE
elif "--habit" in sys.argv:
    from habit16 import MODES, PROFILE
elif "--anchor" in sys.argv:
    from anchor16 import MODES, PROFILE
elif "--difference" in sys.argv:
    from difference16 import MODES, PROFILE
elif "--concept" in sys.argv:
    from concept16 import MODES, PROFILE
elif "--relative" in sys.argv:
    from relative16 import MODES, PROFILE
else:
    from additive16 import MODES, PROFILE
from checkhistory16 import main
from checksocial16 import behavior, verify_behavior

if __name__ == "__main__":
    main("--test" in sys.argv, PROFILE, MODES)
    if "--test" not in sys.argv:
        behavior(PROFILE + "events", MODES)
        verify_behavior(PROFILE + "events", MODES)
