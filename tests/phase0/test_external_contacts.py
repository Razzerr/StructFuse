"""External structure predictions are scored like StructFuse, on our labels.

Pins the conventions of scripts/external_contacts.py: the distance score ranks pairs
by predicted Cbeta distance and its 0.5 threshold is the d <= 8 A contact call;
uncovered residues are predicted non-contacts; Cbeta of a predicted structure is
placed exactly as in our label build (CB, Calpha for glycine, virtual Cbeta);
the PDB/CASP-TS reader ignores ions and nucleic acids; the sequence map follows
identical blocks across gaps.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.external_contacts import (  # noqa: E402
    ATOM14_INDEX,
    THRESHOLD,
    cb_from_atom14,
    coords_on_our_chain,
    map_sequence,
    parse_cb_model,
    prob_from_coords,
    score_chain,
)
from src.data.utils.cb_geometry import virtual_cb  # noqa: E402


def helix_like(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    steps = rng.normal(size=(n, 3))
    steps /= np.linalg.norm(steps, axis=1, keepdims=True)
    return np.cumsum(3.8 * steps, axis=0)


def labels_from(ca: np.ndarray):
    d = np.sqrt(((ca[:, None] - ca[None]) ** 2).sum(-1))
    contact = (d < 8.0).astype(np.float32)
    valid = np.ones_like(contact)
    np.fill_diagonal(valid, 0)
    return contact, valid, d


def test_threshold_is_the_8A_contact_call():
    ca = helix_like(60)
    _, _, d = labels_from(ca)
    p = prob_from_coords(ca, 0, 60)
    assert np.array_equal(p >= THRESHOLD, d <= 8.0)


def test_score_ranks_by_distance():
    ca = helix_like(40, seed=1)
    _, _, d = labels_from(ca)
    p = prob_from_coords(ca, 0, 40)
    iu = np.triu_indices(40, 1)
    # Along decreasing score the distance never decreases (float32 ties allowed).
    order = np.argsort(-p[iu], kind="stable")
    assert np.diff(d[iu][order]).min() > -1e-6


def test_uncovered_residues_are_predicted_non_contacts():
    ca = helix_like(30, seed=2)
    ca[5] = np.nan
    p = prob_from_coords(ca, 0, 30)
    assert (p[5] == 0).all() and (p[:, 5] == 0).all()
    assert (p[np.arange(30) != 5][:, np.arange(30) != 5] > 0).all()


def test_window_is_cut_from_the_full_chain():
    ca = helix_like(500, seed=3)
    p = prob_from_coords(ca, 58, 442)
    assert p.shape == (384, 384)
    assert np.allclose(p, prob_from_coords(ca[58:442], 0, 384))


def test_perfect_structure_scores_like_the_oracle():
    ca = helix_like(120, seed=4)
    contact, valid, _ = labels_from(ca)
    row = score_chain(prob_from_coords(ca, 0, 120), contact, valid, pid="x_A", subset="casp16",
                      cluster_id=1, seq_len=120)
    iu = np.triu_indices(120, 24)
    n_pos = int(contact[iu].sum())
    k = min(120, len(iu[0]))
    assert row["n_pos_long"] == n_pos
    assert abs(row["P@L_long"] - min(n_pos, k) / k) < 1e-6
    assert abs(row["f1_long"] - 1.0) < 1e-9 or n_pos == 0


def _atom(serial, name, resn, ch, resi, x, y=0.0, z=0.0, rec="ATOM  ", alt=" "):
    return (f"{rec}{serial:5d} {name:<4s}{alt}{resn:>3s} {ch}{resi:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00")


def test_reader_places_cbeta_like_the_label_build():
    n, ca, c = np.array([0.0, 1.4, 0.0]), np.array([0.0, 0.0, 0.0]), np.array([1.5, 0.0, 0.0])
    pdb = "\n".join([
        # GLY: Calpha, even with a (spurious) CB record.
        _atom(1, "N", "GLY", "A", 1, 0.0, 1.0), _atom(2, "CA", "GLY", "A", 1, 1.0),
        _atom(3, "CB", "GLY", "A", 1, 50.0),
        # ALA with CB: the CB atom; altloc A wins over B.
        _atom(4, "CA", "ALA", "A", 2, 2.0), _atom(5, "CB", "ALA", "A", 2, 2.5, alt="A"),
        _atom(6, "CB", "ALA", "A", 2, 9.0, alt="B"),
        # SER without CB but with N and C: virtual Cbeta.
        _atom(7, "N", "SER", "A", 3, *n), _atom(8, "CA", "SER", "A", 3, *ca),
        _atom(9, "C", "SER", "A", 3, *c),
        # MSE (HETATM) with only Calpha: Calpha fallback.
        _atom(10, "CA", "MSE", "A", 4, 3.0, rec="HETATM"),
        # LEU with CB but no Calpha: not a residue of our chain.
        _atom(11, "CB", "LEU", "A", 5, 4.0),
        # Calcium ion, RNA phosphate: ignored.
        _atom(12, "CA", "CA", "A", 101, 5.0, 5.0, 5.0, rec="HETATM"),
        _atom(13, "P", "A", "R", 1, 7.0),
        _atom(14, "CA", "LYS", "B", 1, 4.0),
        "ENDMDL",
        _atom(15, "CA", "TRP", "B", 2, 4.0),
    ])
    out = parse_cb_model(pdb)
    assert set(out) == {"A", "B"}
    seq, xyz = out["A"]
    assert seq == "GASM"
    assert xyz[0].tolist() == [1.0, 0.0, 0.0]
    assert xyz[1].tolist() == [2.5, 0.0, 0.0]
    assert np.allclose(xyz[2], virtual_cb(n, ca, c))
    assert np.linalg.norm(xyz[2] - ca) > 1.4  # a real displacement, not Calpha
    assert xyz[3].tolist() == [3.0, 0.0, 0.0]
    assert out["B"][0] == "K"


def test_atom14_cbeta_uses_slot_4_and_glycine_calpha():
    rng = np.random.default_rng(5)
    pos = rng.normal(size=(4, 14, 3))
    exists = np.zeros((4, 14), dtype=bool)
    exists[:, [ATOM14_INDEX["N"], ATOM14_INDEX["CA"], ATOM14_INDEX["C"]]] = True
    exists[[1, 2], ATOM14_INDEX["CB"]] = True     # glycine (0) and residue 3 have no CB
    exists[3, ATOM14_INDEX["CA"]] = False         # ... and residue 3 no Calpha either
    cb = cb_from_atom14(pos, exists, "GAVK")
    assert np.array_equal(cb[0], pos[0, 1])
    assert np.array_equal(cb[1], pos[1, 4]) and np.array_equal(cb[2], pos[2, 4])
    assert np.isnan(cb[3]).all()
    exists[2, ATOM14_INDEX["CB"]] = False
    cb = cb_from_atom14(pos, exists, "GAVK")
    assert np.allclose(cb[2], virtual_cb(pos[2, 0], pos[2, 1], pos[2, 2]))


def test_label_build_and_external_reader_share_the_virtual_cbeta():
    # Static: pdb_utils needs Bio/gemmi, absent from the local env.
    src = (ROOT / "src/data/utils/pdb_utils.py").read_text()
    assert "from src.data.utils.cb_geometry import virtual_cb" in src
    assert "def virtual_cb" not in src


def test_sequence_map_follows_blocks_across_gaps():
    ours = "ACDEFGHIKLMNPQRST"            # deposited chain, residues 7-9 unresolved
    theirs = "MSS" + "ACDEFG" + "WWW" + "HIKLMNPQRST" + "HHHHHH"
    idx, n = map_sequence(ours, theirs)
    assert n == len(ours)
    assert theirs[idx[0]] == "A" and theirs[idx[6]] == "H"
    xyz = np.arange(len(theirs) * 3, dtype=float).reshape(-1, 3)
    ca, n2 = coords_on_our_chain(ours, theirs, xyz)
    assert n2 == n and np.isfinite(ca).all() and np.array_equal(ca[6], xyz[idx[6]])


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_run_all())
