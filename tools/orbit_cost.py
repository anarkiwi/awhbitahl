"""Measure orbit throughput and compare the same workloads across builds."""

from statistics import median
from time import perf_counter

from tqdm import tqdm

from awhbitahl.native import mpu_of


def measure(code, calls, cells, runs):
    image = bytes(4096) + code
    image = image.ljust(65536, b"\0")
    elapsed = []
    for _ in tqdm(range(runs), unit="run"):
        mpu = mpu_of(image)
        start = perf_counter()
        result = mpu.orbit(4096, 0, 10000, calls, cells=cells)
        elapsed.append(perf_counter() - start)
        if result[:2] != ("open", calls + 1):
            raise RuntimeError(result[:2])
    return median(elapsed), result


def main():
    calls = 16384
    counter = bytes.fromhex("e610 d002 e611")
    for name, body in (
        ("counter", b""),
        ("straight", b"\xea" * 1024),
        ("indexed", bytes.fromhex("a610 bd0020 a611 bd0021") * 32),
    ):
        code = counter + body + b"\x60"
        full, first = measure(code, calls, None, 5)
        narrow, second = measure(code, calls, [16, 17], 5)
        if first != second:
            raise RuntimeError(f"{name} projections disagree")
        print(f"{name} calls/s full={calls / full:,.0f} cells={calls / narrow:,.0f}")


if __name__ == "__main__":
    main()
