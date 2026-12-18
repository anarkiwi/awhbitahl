"""Which start states and synthetic runs give a fact (docs/factsources.md).

python tools/facts_where.py SYNTH.pkl --access '$1668:$20A6:load' --json
"""

import sys

from awhbitahl.factsources import main

if __name__ == "__main__":
    sys.exit(main())
