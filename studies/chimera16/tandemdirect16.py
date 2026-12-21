"""Direct conditional checkpoint forecasts without the early casualty path.

Use the same features and continuation ratio models for sides and
dependence as tandemflow, but only the potential endpoint (plant/live)
as a conditioning event. Keep the same plant and resolution marginals.
"""

from tandemflow16 import main

if __name__ == "__main__":
    main("direct")
