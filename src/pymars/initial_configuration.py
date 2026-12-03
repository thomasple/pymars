import numpy as np

from fennol.utils.io import last_xyz_frame
from fennol.utils.periodic_table import PERIODIC_TABLE_REV_IDX, ATOMIC_MASSES
from .utils import us

__all__ = ['read_initial_configuration', 'sample_velocities', 'remove_com_velocity', 'sample_projectiles']


def read_initial_configuration(filename):
    """Read initial configuration from an XYZ file.

    The frame is read and its coordinates are translated so the molecular
    center of mass is at the origin.

    Parameters
    ----------
    filename : str or os.PathLike
        Path to the XYZ file.

    Returns
    -------
    species : numpy.ndarray of int32, shape (n_atoms,)
        Atomic numbers corresponding to the elements in the XYZ frame.
    coordinates : numpy.ndarray, shape (n_atoms, 3)
        Center-of-mass-centered coordinates in angstroms.
    """
    symbols, coordinates, _ = last_xyz_frame(filename)
    species = np.array([PERIODIC_TABLE_REV_IDX[s] for s in symbols], dtype=np.int32)
    masses = ATOMIC_MASSES[species]
    totmass = masses.sum()
    center_of_mass = np.sum(coordinates * masses[:, np.newaxis], axis=0) / totmass
    coordinates -= center_of_mass  # Center at center of mass
    return species, coordinates


def sample_velocities(species, temperature, rng=None, dtype=None):
    """Sample velocities from Maxwell-Boltzmann distribution at given temperature.

    Parameters
    ----------
    species : array_like of int, shape (n_atoms,)
        Atomic numbers.
    temperature : float
        Temperature in kelvin.
    rng : numpy.random.Generator or compatible, optional
        Random number generator. Defaults to NumPy's module-level RNG.
    dtype : numpy dtype, optional
        If provided, cast the returned velocities to this dtype.

    Returns
    -------
    numpy.ndarray, shape (n_atoms, 3)
        Independently sampled velocity vectors in the configured unit system.
    """

    kT = us.K_B * temperature
    masses = ATOMIC_MASSES[species] / us.DA
    stddev = np.sqrt(kT / masses)  # (N,)
    if rng is None:
        rng = np.random
    velocities = (
        rng.normal(0.0, 1.0, size=(species.shape[0], 3)) * stddev[:, None]
    )
    if dtype is not None:
        velocities = velocities.astype(dtype, copy=False)

    return velocities


def remove_com_velocity(coordinates, velocities, species):
    """Remove center-of-mass translation and rigid-body rotation from velocities.

    Coordinates are expected to be relative to the center of mass. The inertia
    tensor must be invertible for the rotational component to be removed.

    Parameters
    ----------
    coordinates : array_like, shape (n_atoms, 3)
        Center-of-mass-relative atomic coordinates.
    velocities : array_like, shape (n_atoms, 3)
        Atomic velocities.
    species : array_like of int, shape (n_atoms,)
        Atomic numbers used to obtain atomic masses.

    Returns
    -------
    numpy.ndarray, shape (n_atoms, 3)
        Velocities with net translational and angular momentum removed.

    Raises
    ------
    numpy.linalg.LinAlgError
        If the coordinates produce a singular moment-of-inertia tensor.
    """

    masses = ATOMIC_MASSES[species]
    totmass = masses.sum()

    com_velocity = np.sum(velocities * masses[:, None], axis=0) / totmass
    velocities = velocities - com_velocity  # Remove center of mass velocity

    # Total angular momentum L = sum_i r_i x (m_i * v_i)
    # shape: (3,)
    L = np.sum(np.cross(coordinates, velocities) * masses[:, None], axis=0)

    # Build the 3x3 moment of inertia tensor I = sum_i m_i [ (r_i·r_i) I_3 - r_i r_i^T ]
    rr = coordinates[:, :, None] * coordinates[:, None, :] 
    r2 = np.trace(rr, axis1=1, axis2=2)[:, None, None] * np.eye(3)[None, :, :]
    I = np.sum(masses[:, None, None] * (r2 - rr), axis=0)

    # Invert inertia tensor to get I^{-1}. This assumes I is non-singular (system not collinear / degenerate).
    I_inv = np.linalg.inv(I)

    # Angular velocity vector omega that corresponds to angular momentum L: omega = I^{-1} L
    omega = I_inv @ L

    # Subtract the rigid-body rotational velocity at each position: v_rot = omega x r
    # After this correction the net angular momentum should be (numerically) zero.
    vcorr = np.cross(omega, coordinates)
    velocities -= vcorr

    return velocities


def sample_projectiles(
    n_projectiles,
    temperature,
    distance,
    max_impact_parameter=0.5,
    projectile_species=18,
    rng=None,
    dtype=None,
):
    """Sample projectile initial positions and velocities for collision simulations.

    Impact points are sampled uniformly over a disk in the y-z plane. Projectiles
    start at x=-distance and travel along +x.

    Parameters
    ----------
    n_projectiles : int
       Number of projectiles to sample.
    temperature : float
       Temperature in kelvin used to set projectile speed.
    distance : float
       Initial distance from the origin along the negative x-axis, in angstroms.
    max_impact_parameter : float, optional
       Radius of the impact-parameter disk, in angstroms. Defaults to 0.5.
    projectile_species : int, optional
       Projectile atomic number. Defaults to 18 (argon).
    rng : numpy.random.Generator or compatible, optional
       Random number generator. Defaults to NumPy's module-level RNG.
    dtype : numpy dtype, optional
       Output dtype. Defaults to float32.

    Returns
    -------
    projectile_positions : numpy.ndarray, shape (n_projectiles, 3)
       Initial positions in angstroms.
    projectile_velocities : numpy.ndarray, shape (n_projectiles, 3)
       Initial velocities in the configured unit system.
    """

    E = 1.5 * us.K_B * temperature  # average kinetic energy per particle
    mass_projectile = ATOMIC_MASSES[projectile_species] / us.DA  # in amu
    v_magnitude = np.sqrt(2 * E / mass_projectile)
    projectile_velocities = np.zeros((n_projectiles, 3), dtype=dtype or np.float32)
    projectile_velocities[:, 0] = v_magnitude  # projectiles move along x

    if rng is None:
        rng = np.random

    # Sample impact parameters uniformly within a circle of radius max_impact_parameter
    r = max_impact_parameter * np.sqrt(rng.uniform(0, 1, size=n_projectiles))
    theta = rng.uniform(0, 2 * np.pi, size=n_projectiles)
    y = r * np.cos(theta)
    z = r * np.sin(theta)
    projectile_positions = np.zeros((n_projectiles, 3), dtype=dtype or np.float32)
    projectile_positions[:, 0] = -distance  # start at -distance along x
    projectile_positions[:, 1] = y
    projectile_positions[:, 2] = z

    return projectile_positions, projectile_velocities
