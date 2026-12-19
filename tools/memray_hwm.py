"""The memory live at a memray capture's high-water mark, summed by the innermost frame of
each allocation's stack in a file matching one of the given names.

python tools/memray_hwm.py CAPTURE.bin [--files synth.py components.py native.py] [--top N]
"""

import argparse
import collections


def by_frame(path, files, top):
    """``[(bytes, frame)]``: the ``top`` frames holding the most at the high-water mark."""
    # pylint: disable-next=import-outside-toplevel,import-error
    from memray import FileReader

    held = collections.Counter()
    for rec in FileReader(path).get_high_watermark_allocation_records(merge_threads=True):
        frame = "other"
        for fn, file, line in rec.stack_trace():
            if any(file.endswith(f) for f in files):
                frame = f"{fn} {file.rsplit('/', 1)[-1]}:{line}"
                break
        held[frame] += rec.size
    return [(n, f) for f, n in held.most_common(top)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("capture")
    ap.add_argument("--files", nargs="+", default=["synth.py", "components.py", "native.py"])
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args(argv)
    for n, frame in by_frame(args.capture, args.files, args.top):
        print(f"{n / 2**30:8.3f} GiB  {frame}")


if __name__ == "__main__":
    main()
