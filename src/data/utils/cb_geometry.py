"""Cβ position by the CASP contact definition, without any structure-file dependency.

Shared by the label build (`pdb_utils.residue_cb`) and the scoring of external
structure predictions (`scripts/external_contacts.py`), so both place Cβ the same way.
"""

from typing import Mapping

import numpy as np


def virtual_cb(n: np.ndarray, ca: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Ideal-geometry Cβ from backbone N, Cα, C (the trRosetta/AF2 pseudo-Cβ constants)."""
    b = ca - n
    cc = c - ca
    a = np.cross(b, cc)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * cc + ca


def beta_position(aa: str, atoms: Mapping[str, np.ndarray]) -> np.ndarray:
    """The CB atom; Cα for glycine; a virtual Cβ from N, Cα, C when a non-glycine
    residue has no CB; Cα when N or C is missing too. `atoms` must hold "CA"."""
    ca = np.asarray(atoms["CA"], dtype=np.float64)
    if aa == "G":
        return ca
    if "CB" in atoms:
        return np.asarray(atoms["CB"], dtype=np.float64)
    if "N" in atoms and "C" in atoms:
        return virtual_cb(np.asarray(atoms["N"], dtype=np.float64), ca,
                          np.asarray(atoms["C"], dtype=np.float64))
    return ca
