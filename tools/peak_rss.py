"""A command's peak resident set: its exit status kept, the largest ``ru_maxrss`` of the
command and the descendants it waited for printed to stderr when it ends.

python tools/peak_rss.py CMD [ARG...]
"""

import resource
import subprocess
import sys
import time


def peak(cmd):
    """``(status, peak_kib, seconds)`` of running ``cmd`` to completion."""
    start = time.perf_counter()
    status = subprocess.run(cmd, check=False).returncode
    took = time.perf_counter() - start
    return status, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, took


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    status, kib, took = peak(argv)
    print(f"peak_rss_kib={kib} peak_rss_gib={kib / 2**20:.2f} seconds={took:.1f}", file=sys.stderr)
    return status


if __name__ == "__main__":
    sys.exit(main())
