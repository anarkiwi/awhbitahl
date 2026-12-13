"""Native drives on threads, stopped together (:class:`~awhbitahl.native.Cancel`)."""

from concurrent.futures import ThreadPoolExecutor

from awhbitahl.native import Cancel


def _beside(first, second):
    """``(first(), None)`` where that is not None, else ``(None, second())``: ``second`` runs
    on a thread of its own meanwhile, its native drives stopped once ``first`` gives a result
    (:class:`~awhbitahl.native.Cancel`)."""
    scope = Cancel()

    def scoped():
        scope.enter()
        try:
            return second()
        finally:
            scope.leave()

    with ThreadPoolExecutor(1) as pool:
        later = pool.submit(scoped)
        try:
            found = first()
        except BaseException:
            scope.cancel()
            raise
        if found is not None:
            scope.cancel()
            return found, None
        return None, later.result()
