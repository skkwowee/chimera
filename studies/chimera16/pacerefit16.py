"""Reproduce prior-tick sensitivity with separate aggregate and local files."""

from pacealert16 import main as alerts
from pacebridge16 import main as winner
from pacecast16 import main as cast

if __name__ == "__main__":
    alerts(repaired=True)
    cast(repaired=True)
    winner(repaired=True)
