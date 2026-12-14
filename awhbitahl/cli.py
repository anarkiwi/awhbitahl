"""awhbitahl: list 6502 images by recursive descent from their entries."""

import argparse
import sys

from jennings import cli as J
from jennings.devices.mpu6502 import MPU
from jennings.disassembler import Disassembler

__all__ = ["main"]


def _follow(img, args, ranges, labels, names):
    """``(listing, code starts, external sources, names)`` of a recursive descent."""
    from awhbitahl.coverage.listing import Listing  # pylint: disable=import-outside-toplevel

    entries = [J._num(e, labels) for e in args.entry] or [lo for lo, _, _ in ranges]
    bounded = [(lo, hi - 1) for lo, hi, n in ranges if n is None and hi > lo]
    inside = [(lo, hi - 1) for lo, hi in img.merged()]
    names = dict(names)
    while True:
        listing = Listing.disassemble(
            img.mem, entries, ranges=bounded, resolve=args.resolve, names=names, inside=inside
        )
        starts = set(listing.lines[:, 1].tolist())
        external = {}
        for a in starts:
            t = J._target(img.mem, a)
            if t is not None and not img.inside(t):
                external[a] = t
        new = {t: "X%04X" % t for t in external.values() if t not in names}
        if not new:
            return listing, starts, external, names
        names.update(new)


def cmd_dis(img, args, labels, names):
    ranges = J._ranges(args, img, labels, args.count)
    listing, starts, external, names = _follow(img, args, ranges, labels, names)
    if args.source:
        names = J._labelled(img, ranges, names, starts)
        spans = [(lo, hi) for lo, hi, n in ranges if n is None] or img.merged()
        print(J._source(img, spans, starts, names), end="")
        return
    data = []
    for line in list(filter(None, listing.source.splitlines())) + ["FFFF+"]:
        a = int(line[:4], 16)
        if ".byte" in line:
            if data and data[-1][1] == a:
                data[-1][1] = a + line.count("$")
            else:
                data.append([a, a + line.count("$")])
            continue
        for lo, hi in data:
            rows = J._rows(img.mem, lo, hi, None, (), names)
            for row in J._dis_lines(img.mem, rows, None, names):
                print(J._strip(row, not args.no_bytes))
        data = []
        if line != "FFFF+":
            print(J._strip(line + ("  ; external" if a in external else ""), not args.no_bytes))


def cmd_xref(img, args, labels, names):
    want = [(a, a + 1) for a in (J._num(t, labels) for t in args.addresses)]
    want += [J._span(r, labels, 1) for r in args.range]
    if not want:
        raise J.CliError("give ADDR or --range")
    spans = [(lo, hi, None) for lo, hi in img.merged()]
    _, starts, _, names = _follow(img, args, spans, labels, names)
    dis = Disassembler(MPU(memory=img.mem), J._Names(names))
    for lo, hi, _ in spans:
        for a, _, code in J._rows(img.mem, lo, hi, starts=starts):
            kind, t = J._operand(img.mem, a) if code else (None, None)
            if kind and any(x <= t < y for x, y in want):
                print("%04X  %-6s  %s" % (a, kind, dis.instruction_at(a)[1]))


_ENTRY = J._arg("-e", "--entry", action="append", default=[], metavar="ADDR")
_RESOLVE = J._arg("--resolve", action="store_true", help="follow constant jump tables")
_COMMANDS = {
    "dis": (
        cmd_dis,
        "disassemble what a recursive descent from the entries (or the ranges) reaches",
        [
            J._RANGES,
            J._arg("-n", "--count", type=int, default=32, help="instructions for a bare LO"),
            J._arg("--no-bytes", action="store_true"),
            _ENTRY,
            _RESOLVE,
            J._arg("--source", action="store_true", help="emit ACME source"),
        ],
    ),
    "xref": (
        cmd_xref,
        "instructions a recursive descent reaches that reference addresses",
        [
            J._arg("addresses", nargs="*", metavar="ADDR"),
            J._arg("--range", action="append", default=[], metavar="LO:HI"),
            _ENTRY,
            _RESOLVE,
        ],
    ),
}


def _parser():
    image = argparse.ArgumentParser(add_help=False)
    image.add_argument("image", metavar="IMAGE", help="PATH[@ADDR]: raw bytes loaded at ADDR")
    image.add_argument("--base", metavar="ADDR", help="load address of IMAGE without @ADDR")
    image.add_argument("--overlay", action="append", default=[], metavar="PATH[@ADDR]")
    image.add_argument("--labels", action="append", default=[], metavar="FILE")
    image.add_argument("-D", dest="define", action="append", default=[], metavar="NAME=ADDR")
    ap = argparse.ArgumentParser(prog="awhbitahl", description=__doc__.split("\n", maxsplit=1)[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name, (fn, text, spec) in _COMMANDS.items():
        p = sub.add_parser(name, parents=[image], help=text, description=text)
        for flags, kw in spec:
            p.add_argument(*flags, **kw)
        p.set_defaults(fn=fn)
    return ap


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        img, labels, names = J._load(args)
        args.fn(img, args, labels, names)
    except J.CliError as e:
        print("awhbitahl: error: %s" % e, file=sys.stderr)
        return 1
    return 0
