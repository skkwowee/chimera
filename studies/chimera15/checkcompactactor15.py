"""Score the smaller geometry-conditioned pathway with the same diagnostics."""

from actor15 import MODES
from actorcal15 import main as calibrate
from checkactor15 import audit
from checkonset15 import main as players
from checktiming15 import main as team
from compactactor15 import check
from jointgain15 import main as joint

if __name__ == "__main__":
    check()
    prefix = "compactactor"
    audit(prefix=prefix)
    calibrate(prefix=prefix)
    team(prefix)
    players(prefix, MODES)
    joint(prefix)
