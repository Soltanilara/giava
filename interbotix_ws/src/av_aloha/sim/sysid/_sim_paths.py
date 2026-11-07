"""Put sim/ (and through it the giava trees) on sys.path for the sysid tools.

    import _sim_paths  # noqa: F401   (first import)
"""
import sys
from pathlib import Path

_SIM = Path(__file__).resolve().parent.parent
if str(_SIM) not in sys.path:
    sys.path.insert(1, str(_SIM))

import _giava_paths  # noqa: E402,F401
