"""awhbitahl: orbits and certificates of repeatedly called 6502/6510 routines.

What a run does (:mod:`awhbitahl.trace`), the native drivers over a jennings MPU
(:mod:`awhbitahl.native`), the observation and model that certify an entry's calls
(:mod:`awhbitahl.planned`), run facts (:mod:`awhbitahl.facts`, :mod:`awhbitahl.runfacts`) and
synthetic facts (:mod:`awhbitahl.synth`). See ``docs/``.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("awhbitahl")
except PackageNotFoundError:  # pragma: no cover - source tree without metadata
    __version__ = "0.0.0"
