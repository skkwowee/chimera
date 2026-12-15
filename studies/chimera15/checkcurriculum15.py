"""Score every assignment schedule on the same original windows and matched pairs."""

from checkonset15 import main as players
from checktiming15 import main as team
from curriculum15 import MODES, test

if __name__ == "__main__":
    test()
    team("curriculum")
    players("curriculum", MODES)
