"""Run sequentially with risk, inner and bridge arguments after poseprior16."""

import sys

from delaybridge16 import main as bridge
from delayinner16 import main as inner
from delayrisk16 import main as risk

if __name__ == "__main__":
    {"risk": risk, "inner": inner, "bridge": bridge}[sys.argv[1]](repaired=True)
