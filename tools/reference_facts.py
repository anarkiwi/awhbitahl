"""The start states and volatile ranges of PSID files, as the planned tools take them."""

import os
import pathlib
import sys


def states_of(path):
    """``(play, states)`` of the PSID at ``path``: its play entry and each song's start image."""
    sys.path.insert(0, os.environ["GI"] + "/tools")
    # pylint: disable-next=import-outside-toplevel,import-error
    from sidtrace import psid_parts

    # pylint: disable-next=import-outside-toplevel,import-error
    from transliterate import song_states

    psid = pathlib.Path(path).read_bytes()
    return psid_parts(psid)[2], [bytes(s.memory) for s in song_states(psid)]


def volatile():
    """The C64's volatile ranges as the lift gives them."""
    # pylint: disable-next=import-outside-toplevel,import-error
    from vagrant_moses.memmap import VOLATILE

    return VOLATILE
