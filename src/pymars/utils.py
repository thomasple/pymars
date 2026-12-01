from fennol.utils.atomic_units import UnitSystem
from fennol.utils.periodic_table import PERIODIC_TABLE
import numpy as np
import jax.numpy as jnp
import jax

__all__ = ['us','format_batch_conformations','update_conformation','get_composition_string']

us = UnitSystem(L="angstrom",T="ps",E="kcalpermol")

class _Tee:
    """File-like object that writes to multiple streams at once.

    Used to mirror stdout to both the terminal and an on-disk log file
    (e.g. <prefix>.out), without requiring the user to redirect manually.
    """
    def __init__(self, *streams):
        self._streams = streams

    def write(self, data):
        for s in self._streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self._streams:
            s.flush()
            
def format_batch_conformations(species,coordinates,total_charge=0):
    """Format batch conformations into a dictionary for FeNNol model processing.

    Parameters
    ----------
    species : array_like of int, shape (n_atoms,)
        Atomic numbers shared by all conformations.
    coordinates : array_like, shape (batch_size, n_atoms, 3)
        Coordinates for each conformation.
    total_charge : int, optional
        Total charge assigned to every conformation. Defaults to zero.

    Returns
    -------
    dict
        FeNNol inputs with flattened ``species`` and ``coordinates`` arrays,
        per-conformation ``natoms`` and ``total_charge`` arrays, and a
        ``batch_index`` mapping each atom to its conformation.
    """
    
    batch_size, Nat = coordinates.shape[0:2]
    species_batch = np.tile(species, batch_size)  # (M * Nat,)
    coordinates_batch = coordinates.reshape(-1, 3)  # (M * Nat, 3)
    batch_index = np.repeat(np.arange(batch_size,dtype=np.int32), Nat)  # (M * Nat,)
    natoms_batch = np.array([Nat] * batch_size,dtype=np.int32)  # list of length M
    use_x64 = bool(jax.config.read("jax_enable_x64"))
    coord_dtype = jnp.float64 if use_x64 else jnp.float32
    return {
        'species': jnp.array(species_batch, dtype=jnp.int32),
        'coordinates': jnp.array(coordinates_batch, dtype=coord_dtype),
        'natoms': jnp.array(natoms_batch, dtype=jnp.int32),
        'batch_index': jnp.array(batch_index, dtype=jnp.int32),
        'total_charge': jnp.array([total_charge] * batch_size, dtype=jnp.int32),
    }

def update_conformation(conformation, new_coordinates):
    """Update coordinates in a batch conformation dictionary.

    Parameters
    ----------
    conformation : dict
        Existing packed FeNNol conformation dictionary.
    new_coordinates : array_like, shape (batch_size, n_atoms, 3)
        Replacement coordinates.

    Returns
    -------
    dict
        A shallow copy of ``conformation`` with flattened, dtype-adjusted
        ``coordinates``; all other entries are preserved.
    """
    use_x64 = bool(jax.config.read("jax_enable_x64"))
    coord_dtype = jnp.float64 if use_x64 else jnp.float32
    return {**conformation, 'coordinates': jnp.asarray(new_coordinates.reshape(-1,3),dtype=coord_dtype)}

def get_composition_string(species):
    """Get a string representation of the composition from species array.

    Parameters
    ----------
    species : array_like of int
        Atomic numbers.

    Returns
    -------
    str
        Composition string such as ``"O1_H2"``.
    """
    species_set, counts = np.unique(species, return_counts=True)
    composition_str = "_".join(
        f"{PERIODIC_TABLE[int(s)]}{int(n)}" for s, n in zip(species_set, counts)
    )
    return composition_str


def write_xyz_frame(f, symbols, coordinates, charges=None, **kwargs):
    """Write one XYZ frame to an open text stream.

    The comment text is supplied as ``comment=...`` and optional charges are
    appended as a fifth field on each atom row.

    Parameters
    ----------
    f : text file object
        Writable stream receiving the frame.
    symbols : sequence of str
        Chemical symbols, one per atom.
    coordinates : array_like, shape (n_atoms, 3)
        Cartesian coordinates.
    charges : array_like, shape (n_atoms,), optional
        Per-atom charges to append to the coordinate rows.
    **kwargs
        Optional ``comment`` string for the second XYZ line. Other keyword
        arguments are ignored.

    Returns
    -------
    None
        Writes and flushes the XYZ frame.

    Raises
    ------
    ValueError
        If ``charges`` does not contain one value per symbol.
    """
    nat = len(symbols)
    comment = kwargs.get("comment", "")
    f.write(f"{nat}\n")
    f.write(f"{comment}\n")

    if charges is not None:
        charges = np.asarray(charges).reshape(-1)
        if charges.shape[0] != nat:
            raise ValueError(f"charges must have length {nat}, got shape {charges.shape}")
    
    for i in range(nat):
        if charges is not None:
            #print(f"DEBUG: charges: {charges}")
            f.write(
                f"{symbols[i]:3} {coordinates[i,0]: 15.5e} {coordinates[i,1]: 15.5e} {coordinates[i,2]: 15.5e}    {float(charges[i]): .6f}\n"
            )
        else:
            f.write(
                f"{symbols[i]:3} {coordinates[i,0]: 15.5e} {coordinates[i,1]: 15.5e} {coordinates[i,2]: 15.5e}\n"
            )
    f.flush