import numpy as np
import math
from scipy.spatial.transform import Rotation as R
import numpy as np

__all__ = ['apply_random_rotation', 'uniform_orientation', 'random_orientations']

def apply_random_rotation(coords, n_rotations=None, rng=None):
    """Apply one or more uniformly sampled 3D rotations to coordinates.

    Parameters
    ----------
    coords : array_like, shape (n_atoms, 3)
        Coordinates or vectors to rotate.
    n_rotations : int, optional
        Number of independent rotations. If omitted, one rotation is applied
        and the batch dimension is removed from the result.
    rng : int or numpy.random.Generator or numpy.random.RandomState, optional
        Random state passed to ``scipy.spatial.transform.Rotation.random``.

    Returns
    -------
    numpy.ndarray
        Rotated coordinates with shape ``(n_atoms, 3)`` when ``n_rotations`` is
        omitted, otherwise ``(n_rotations, n_atoms, 3)``.
    """
    nrot = 1 if n_rotations is None else n_rotations
    # angles = np.random.uniform(0,2*np.pi,size=(nrot,3))
    # M = R.from_euler('zyx', angles, degrees=False).as_matrix() # (nrot,3,3)
    M = R.random(nrot, random_state=rng).as_matrix()  # (nrot,3,3)

    rotated_coordinates = np.einsum('rij,nj->rni', M, coords)
    return rotated_coordinates[0] if n_rotations is None else rotated_coordinates

def uniform_orientation(n,indices=None, offset=0.5):
    """Generate unit vectors on a Fibonacci-lattice spherical grid.

    Parameters
    ----------
    n : int
        Number of points defining the grid.
    indices : int or array_like of int, optional
        Grid index or indices to return. If omitted, return the whole grid.
    offset : float, optional
        Offset used to distribute points along the polar direction. Defaults
        to 0.5.

    Returns
    -------
    numpy.ndarray
        One vector with shape ``(3,)`` when ``indices`` is an integer; otherwise
        an array with shape ``indices.shape + (3,)`` or ``(n, 3)`` if indices
        are omitted.
    """
    one_vec = False
    if indices is None:
        i = np.arange(n)
    elif isinstance(indices, int):
        i = np.array([indices])
        one_vec = True
    else:
        i = np.asarray(indices)
    assert np.all((i >= 0) & (i < n)), "Indices must be in the range [0, n-1]"

    theta = (math.pi * i * (1 + math.sqrt(5))) % (2 * math.pi)
    phi = np.arccos(1 - 2 * (i + offset) / (n - 1 + 2 * offset))
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    oris = np.stack((x, y, z), axis=-1)
    if one_vec:
        return oris[0]
    return oris

def apply_fibonacci_random_rotation(coords,n=1000, n_rotations=None):
    """Rotate coordinates using randomly selected Fibonacci-grid axes.

    Parameters
    ----------
    coords : array_like, shape (n_atoms, 3)
        Coordinates or vectors to rotate.
    n : int, optional
        Number of axes in the spherical Fibonacci grid. Defaults to 1000.
    n_rotations : int, optional
        Number of independent rotations. If omitted, return one rotated array
        without a leading batch dimension.

    Returns
    -------
    numpy.ndarray
        Rotated coordinates with shape ``(n_atoms, 3)`` when ``n_rotations`` is
        omitted, otherwise ``(n_rotations, n_atoms, 3)``.
    """
    nrot = 1 if n_rotations is None else n_rotations
    indices = np.random.randint(0,n, size=nrot)
    axis = uniform_orientation(n, indices=indices)
    angle = np.random.uniform(0, 2*np.pi,size=nrot)
    M = R.from_rotvec(angle * axis).as_matrix()
    rotated_coordinates = np.einsum('rij,nj->rni', M, coords)
    return rotated_coordinates[0] if n_rotations is None else rotated_coordinates


def random_orientations(size,n=10_000):
    """Sample unit orientation vectors from a Fibonacci spherical grid.

    Grid indices are sampled independently with replacement using NumPy's
    module-level random number generator.

    Parameters
    ----------
    size : int or tuple of int
        Number of orientation vectors to sample, or the dimensions of the
        returned sample array.
    n : int, optional
        Number of points in the spherical grid. Defaults to 10,000.

    Returns
    -------
    numpy.ndarray
        Sampled unit vectors, with shape ``(size, 3)`` for an integer size or
        ``size + (3,)`` when ``size`` is a tuple.
    """
    indices = np.random.randint(0, n, size=size)
    orientations = uniform_orientation(n,indices=indices)
    return orientations
