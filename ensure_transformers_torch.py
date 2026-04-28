"""
Run/import *before* `import transformers` in Jupyter or scripts.

If USE_TF is set to a truthy value (e.g. 1), Hugging Face disables PyTorch and
AutoModel* raises "PyTorch ... not found" even when torch is installed.
"""
from __future__ import annotations

import os

_TRUE = {"1", "ON", "YES", "TRUE"}

if os.environ.get("USE_TF", "AUTO").upper() in _TRUE:
    os.environ["USE_TF"] = "AUTO"
