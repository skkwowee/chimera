"""Reproduce alert, response and winner-adjustment sensitivity with prior-tick poses."""

from delayalert16 import main as alerts
from delayanswer16 import main as answer
from delaycast16 import main as cast
from delayresid16 import main as residual

if __name__ == "__main__":
    alerts(repaired=True)
    cast(repaired=True)
    residual(repaired=True)
    answer(repaired=True)
