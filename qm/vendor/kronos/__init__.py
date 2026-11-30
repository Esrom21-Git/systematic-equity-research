"""Vendored copy of the model package from shiyu-coder/Kronos (MIT, (c) 2025 ShiYu).

Upstream: https://github.com/shiyu-coder/Kronos
Commit:   67b630e67f6a18c9e9be918d9b4337c960db1e9a (2026-04-13)
Files:    model/kronos.py, model/module.py, LICENSE -- copied verbatim except for
          one patch to kronos.py, which replaced

              sys.path.append("../")
              from model.module import *

          with a package-relative `from .module import *`. Nothing else was changed,
          so a diff against upstream should show exactly those two lines.

Vendored so the Kronos benchmark needs no `git clone` and no sys.path injection at
runtime. Pretrained weights still come from Hugging Face on first use, which is why
kronos_signal.TRAINING_CUTOFF still applies to this forecaster. Our own forecaster
in qm/forecaster.py has no such restriction.

Importing this module requires the `kronos` extra: pip install -e ".[kronos]"

Known upstream issue, left unpatched on purpose so this copy stays auditable against
upstream: kronos.py uses `Series.dt.weekday`, which pandas 4 removes. Our pyproject
pins `pandas>=2.2` with no upper bound, so a pandas 4 upgrade will break the Kronos
benchmark (not our own forecaster). Fix it then by pulling a newer upstream commit
rather than editing this copy.
"""

from .kronos import Kronos, KronosPredictor, KronosTokenizer

__all__ = ["Kronos", "KronosPredictor", "KronosTokenizer"]
