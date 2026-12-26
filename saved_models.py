"""Trained models on disk, so that scenarios of the same sales history do not train again.

The file name of a model holds a fingerprint of everything it learned from: the training data, the
settings, the code and the LightGBM version. A run finds a model only when all of that is the same;
new sales, or turning weather or discounts on, give another name and a new model. The weather,
discounts and purchase orders of the forecast days are not training data, so all scenarios of one
history share the same models. Old models are never deleted.

The files list the item codes they were trained on: keep them as private as the sales data.
"""
import hashlib
import os

import lightgbm as lgb
import numpy as np
import pandas as pd


def add_argument(ap):
    ap.add_argument("--model-dir", default=None,
                    help="forecast: folder for trained models. A model trained on the same data "
                         "and settings is loaded from it; otherwise the new one is saved there")


def fingerprint(*parts):
    """Hash of tables, arrays, files (given as open binary files) and plain values."""
    h = hashlib.sha256(lgb.__version__.encode())
    for part in parts:
        if isinstance(part, pd.DataFrame):
            h.update(repr([(c, str(t)) for c, t in part.dtypes.items()]).encode())
            for name in part.columns:
                h.update(pd.util.hash_pandas_object(part[name], index=False)
                         .to_numpy().tobytes())
        elif isinstance(part, np.ndarray):
            h.update(f"{part.dtype}{part.shape}".encode())
            h.update(np.ascontiguousarray(part).tobytes())
        elif hasattr(part, "read"):
            h.update(part.read().replace(b"\r\n", b"\n"))
        else:
            h.update(repr(part).encode())
        h.update(b";")
    return h.hexdigest()[:16]


def source_fingerprint(path):
    with open(path, "rb") as fh:
        return fingerprint(fh)


def load(path):
    """The model saved at path, or None."""
    return lgb.Booster(model_file=path) if os.path.exists(path) else None


def save(model, path, rounds):
    """Save the first `rounds` trees. A stopped run never leaves half a file under this name."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    model.save_model(tmp, num_iteration=rounds)
    os.replace(tmp, path)
