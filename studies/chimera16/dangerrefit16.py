"""Recheck spectator exposure and gun forecasts from previous-tick pace inputs."""

from dangercast16 import main as cast
from pacecastdanger16 import main as alerts
from pacedanger16 import main as danger

if __name__ == "__main__":
    alerts(repaired=True)
    danger(repaired=True)
    cast(repaired=True)
