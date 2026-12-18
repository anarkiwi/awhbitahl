"""The cost record of each start state's certification (docs/cost.md).

python tools/facts_cost.py FACTS.pkl --json
"""

import sys

from awhbitahl.costreport import main

if __name__ == "__main__":
    sys.exit(main())
