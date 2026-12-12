"""Wait for verified files from acquire.py, then execute the frozen test once."""

import time

from acquire import lock, root
from evaluate import main
from extract import build, extract

if __name__ == "__main__":
    for series in lock["cohort"]:
        for f in series["maps"]:
            path = root / f["path"]
            while not path.exists():
                time.sleep(15)
            try:
                print("preflight", path, extract(path)[2], flush=True)
            except Exception as ex:
                print("preflight failed", path, repr(ex), flush=True)
    build()
    main()
