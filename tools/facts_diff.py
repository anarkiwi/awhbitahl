"""Two facts' elements compared, each difference with its origins (docs/factsources.md).

python tools/facts_diff.py A.pkl B.pkl --json --check
"""

import sys

from awhbitahl.factsdiff import main

if __name__ == "__main__":
    sys.exit(main())
