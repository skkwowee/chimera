"""Complete the map-excluded history by coordinate comparison for the first seed block."""

from ablate15 import transform
from transfer15 import main

if __name__ == "__main__":
    main({"shortxyz": (1, True)}, prefix="mapshort", transform=lambda inputs, name: transform(inputs, "xyz"))
