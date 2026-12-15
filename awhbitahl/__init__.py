"""awhbitahl: orbits and certificates of repeatedly called 6502/6510 routines.

What a run does (:mod:`awhbitahl.trace`), the native drivers over a jennings MPU
(:mod:`awhbitahl.native`), memoised orbits
(:mod:`awhbitahl.memo`), autonomous components (:mod:`awhbitahl.components`), segments
(:mod:`awhbitahl.segments`), certificates and their verification (:mod:`awhbitahl.certificate`),
run facts (:mod:`awhbitahl.facts`, :mod:`awhbitahl.runfacts`) and the orbit of an entry
(:mod:`awhbitahl.orbit`). See ``docs/``.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("awhbitahl")
except PackageNotFoundError:  # pragma: no cover - source tree without metadata
    __version__ = "0.0.0"
