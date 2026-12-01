import numpy as onp
from .utils import us
import jax.numpy as jnp

def setup_repulsion_potential(target_species, projectile_species, use_jax=False):
    """Setup a ZBL repulsion potential between projectiles and target atoms.

    Parameters
    ----------
    target_species : array_like of int, shape (n_atoms,)
        Atomic numbers for the target atoms.
    projectile_species : int
        Projectile atomic number.
    use_jax : bool, optional
        Use JAX operations in the returned function when true; otherwise use
        NumPy. Defaults to false.

    Returns
    -------
    callable
        A function accepting batched target coordinates with shape
        ``(batch_size, n_atoms, 3)`` and projectile coordinates with shape
        ``(batch_size, 3)``. It returns repulsion energies
        ``(batch_size,)``, target forces ``(batch_size, n_atoms, 3)``, and
        projectile forces ``(batch_size, 3)``.
    """

    d = 0.46850
    p = 0.23
    alphas = onp.array((3.19980, 0.94229, 0.40290, 0.20162))
    cs = onp.array((0.18175273, 0.5098655, 0.28021213, 0.0281697))[None,:]

    Z = target_species.astype(onp.float32)
    Zb = float(projectile_species)
    Zpij = (Z**p + Zb**p)/d

    alphaij = -alphas[None,:]*Zpij[:,None]

    Zij = Z*Zb *us.BOHR/us.HARTREE 
    np = jnp if use_jax else onp

    def repulsion_energies_and_forces(coordinates, projectile_coordinates):
        """Compute batched repulsion energies and forces.

        Parameters
        ----------
        coordinates : array_like, shape (batch_size, n_atoms, 3)
            Target coordinates.
        projectile_coordinates : array_like, shape (batch_size, 3)
            Projectile coordinates.

        Returns
        -------
        energies : array, shape (batch_size,)
            Repulsion energies in the configured energy units.
        forces : array, shape (batch_size, n_atoms, 3)
            Repulsion forces on target atoms.
        projectile_forces : array, shape (batch_size, 3)
            Repulsion forces on projectiles.
        """
        vecs = coordinates - projectile_coordinates[:,None,:]  # (batch_size,N,3)
        rij = np.linalg.norm(vecs,axis=-1)  # (batch_size,N)
        dirs = vecs/rij[:,:,None]  # (batch_size,N,3)
        phis = cs*np.exp(alphaij*rij[:,:,None])  # (batch_size,N,4)
        dphis_dr = alphaij*phis  # (batch_size,N,4)

        phi = np.sum(phis,axis=-1)  # (batch_size,N)
        dphi_dr = np.sum(dphis_dr,axis=-1)  # (batch_size,N)

        energies = np.sum(Zij[None,:]*phi/rij,axis=-1)  # (batch_size,)

        forces_magnitudes = Zij[None,:]*(dphi_dr/rij - phi/(rij**2))  # (batch_size,N)
        forces = -forces_magnitudes[:,:,None]*dirs  # (batch_size,N,3)
        projectile_forces = -np.sum(forces,axis=1)  # (batch_size,3)

        return energies, forces, projectile_forces

    return repulsion_energies_and_forces



