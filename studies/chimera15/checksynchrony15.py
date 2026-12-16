"""Compare simultaneous and delayed group motion with matched histories."""

from checkhistoryorder15 import main
from synchrony15 import MODES, check

if __name__ == "__main__":
    check()
    main(False, ("synchrony", MODES, "sync0", ("sync",)))
