import numpy as np
from pathlib import Path
import os

from ase.atoms import Atoms
from ase.io import read, write
from ase.build import minimize_rotation_and_translation

try:
    from ase.mep import NEB
except ImportError:
    from ase.neb import NEB
from ase.optimize import LBFGS
from fennol.ase import FENNIXCalculator
from sella import Sella

from fennol.models import FENNIX
from fennol.utils.periodic_table import PERIODIC_TABLE_REV_IDX
from fennol.utils.atomic_units import au
from fennol.utils.io import last_xyz_frame

from pymars.utils import write_xyz_frame, format_batch_conformations, us

def _coerce_atoms(endpoint):
    """Return an endpoint as an independent ASE ``Atoms`` object.

    Parameters
    ----------
    endpoint : str, os.PathLike, or ase.Atoms
        Geometry file path or ASE structure.

    Returns
    -------
    ase.Atoms
        A copy of the input structure, or the structure read from the path.
    """
    if isinstance(endpoint, Atoms):
        return endpoint.copy()
    return read(endpoint)


def run_tsopt(xyz_file,  model_file, log_file, outfile=None, total_charge=0, fmax=0.2, max_steps=1000):
    """Optimize a first-order transition state with the Sella optimizer.

    Writes the optimized geometry and an XYZ-formatted optimization
    trajectory. By default, the geometry filename is based on ``xyz_file``;
    for an ASE ``Atoms`` input it is based on ``log_file``.

    Parameters
    ----------
    xyz_file : str, os.PathLike, or ase.Atoms
        Initial transition-state guess, either an XYZ file or an ASE structure.
    model_file : str or os.PathLike
        Path to the FeNNIX model file.
    log_file : str or os.PathLike
        Sella log output path.
    outfile : str or os.PathLike, optional
        Destination for the optimized XYZ geometry.
    total_charge : int, optional
        Total molecular charge. Defaults to zero.
    fmax : float, optional
        Sella force convergence threshold in eV/angstrom. Defaults to 0.2.
    max_steps : int, optional
        Maximum number of Sella optimization steps. Defaults to 1,000.

    Returns
    -------
    tuple
        ``(atoms, output_file)`` where ``atoms`` is the optimized ASE
        ``Atoms`` object and ``output_file`` is its path as a ``Path``.
    """

    atoms = _coerce_atoms(xyz_file)
    if isinstance(xyz_file, Atoms):
        print(f"Using ASE Atoms object with {len(atoms)} atoms for TS optimization.")
    else:
        print(f"Reading coordinates from: {xyz_file}")
        print(f"Read {len(atoms)} atoms.")
    species = np.array([PERIODIC_TABLE_REV_IDX[s] for s in atoms.get_chemical_symbols()], dtype=np.int32)
    nat = len(species)

    #Setting up total charge for the system
    if total_charge != 0:
        print(f"Using total charge of {total_charge} for the system.")
    inputs = {
        "species": species,
        "natoms": np.array([nat], dtype=np.int32),
        "batch_index": np.array([0] * nat, dtype=np.int32),
        "total_charge": np.array([total_charge], dtype=np.int32),
    }
    charges = np.zeros(nat); charges[0] = total_charge
    atoms.set_initial_charges(charges)

    # Load the FENNIX model
    model_file = Path(model_file)
    assert model_file.exists(), f"Model file {model_file} does not exist"
    model = FENNIX.load(model_file, use_atom_padding=False)
    #convert = au.KCALPERMOL / model.Ha_to_model_energy 

    # Optimize the geometry using Sella optimizer (RS-PRFO)
    #print("Setup transition state optimization...")
    atoms.calc = FENNIXCalculator(model, inputs=inputs, gpu_preprocessing=True)
    if outfile:
        output_file = Path(outfile)
    elif isinstance(xyz_file, Atoms):
        output_file = Path(log_file).with_name("tsopt.xyz")
    else:
        output_file = Path(xyz_file).with_suffix(".tsopt.xyz")
    bintraj_file = output_file.with_suffix(".trj")
    traj_file = output_file.with_suffix(".traj.xyz")
    print(f"Transition state optimization trajectory will be saved to: {traj_file}")
    print("Initialization complete.")
    # Hessian-based saddle point optimization (default Sella behavior)
    opt = Sella(
            atoms,
            order=1,           # 1 = TS (saddle point), 0 = minimum
            trajectory=str(bintraj_file),
            logfile=str(log_file),
        )
    
    print("Starting transition state optimization...")
    opt.run(fmax=fmax, steps=max_steps)

    # convert .trj to .xyz
    traj_frames = read(str(bintraj_file), index=":")  # ":" reads all frames
    # extxyz requires string keys; Sella stores non-string keys in atoms.info
    for i, frame in enumerate(traj_frames):
        energy = frame.get_potential_energy()
        fmax = np.sqrt((frame.get_forces()**2).sum(axis=1).max())  # ASE's convergence measure
        frame.calc = None                # drop forces/results from the comment line
        frame.info.clear()              # remove Sella's non-string/garbage keys
        frame.info['step'] = i          # frame number
        frame.info['energy'] = energy   # energy in eV
        frame.info['fmax'] = fmax
        print(f"Frame {i}: Energy = {energy:.6f} eV, fmax = {fmax:.6f} eV/Å")

    write(str(traj_file), traj_frames)

    # delete the binary .trj
    bintraj_file.unlink()

    print("\n")
    print("################################################################################")
    print(f"Final energy: {atoms.get_potential_energy():.6f} eV")

    write(f"{str(output_file)}", atoms)

    print(f"Transition state optimization completed. Final geometry saved to {output_file}.")
    print("################################################################################")

    return atoms, output_file


def run_tssrc(xyz_file1, xyz_file2, model_file, log_file, n_images=12, outfile=None, total_charge=0, max_steps=1000, fmax=0.3, mode="loose"):
    """Search a reactant-to-product path with NEB and select a TS guess.

    Endpoints are aligned before interpolation. The workflow relaxes an
    interpolated band, performs a climbing-image pass, and optionally performs
    a local zoom refinement when ``mode="tight"``. It writes the resulting
    highest-energy image as an XYZ guess; final Sella optimization is a
    separate operation.

    Parameters
    ----------
    xyz_file1 : str, os.PathLike, or ase.Atoms
        Reactant endpoint.
    xyz_file2 : str, os.PathLike, or ase.Atoms
        Product endpoint.
    model_file : str or os.PathLike
        Path to the FeNNIX model file.
    log_file : str or os.PathLike
        NEB log path; trajectory files are created beside it.
    n_images : int, optional
        Number of intermediate images, excluding the two endpoints. Defaults
        to 12.
    outfile : str or os.PathLike, optional
        Destination for the selected transition-state guess. Defaults to
        ``ts_guess.xyz`` beside ``log_file``.
    total_charge : int, optional
        Total molecular charge. Defaults to zero.
    max_steps : int, optional
        Maximum optimizer steps for each NEB stage. Defaults to 1,000.
    fmax : float, optional
        Force threshold for the first NEB stage in eV/angstrom. The climbing
        image stage uses half this value. Must be positive.
    mode : {"loose", "tight"}, optional
        ``"loose"`` runs the two standard NEB stages; ``"tight"`` also runs a
        local refinement around the peak. Defaults to ``"loose"``.

    Returns
    -------
    tuple
        ``(ts_guess, guess_file)`` where ``ts_guess`` is an ASE ``Atoms``
        object and ``guess_file`` is the written path as a ``Path``.

    Raises
    ------
    ValueError
        If ``fmax`` is not positive.
    """
    if fmax <= 0:
        raise ValueError(f"fmax must be a positive value. Received: {fmax}")
    else:
        fmax_neb = fmax
        fmax_ci = fmax / 2.0  # For the climbing image,
    # Setting up inputs for the FENNIX model
    atoms1 = _coerce_atoms(xyz_file1)
    atoms2 = _coerce_atoms(xyz_file2)

    species = np.array([PERIODIC_TABLE_REV_IDX[s] for s in atoms1.get_chemical_symbols()], dtype=np.int32)
    nat = len(species)

    #Setting up total charge for the system
    if total_charge != 0:
        print(f"Using total charge of {total_charge} for the system.")
    inputs = {
        "species": species,
        "natoms": np.array([nat], dtype=np.int32),
        "batch_index": np.array([0] * nat, dtype=np.int32),
        "total_charge": np.array([total_charge], dtype=np.int32),
    }
    charges = np.zeros(nat); charges[0] = total_charge
    atoms1.set_initial_charges(charges)
    atoms2.set_initial_charges(charges)

    # Load the FENNIX model
    model_file = Path(model_file)
    assert model_file.exists(), f"Model file {model_file} does not exist"
    model = FENNIX.load(model_file, use_atom_padding=False)

    # Nudged Elastic Band (NEB) sequence
    # 1. Setup endpoints for NEB
    # Attach FENNIX calculator to the endpoints
    atoms1.calc = FENNIXCalculator(model, inputs=inputs, gpu_preprocessing=True)
    atoms2.calc = FENNIXCalculator(model, inputs=inputs, gpu_preprocessing=True)
    
    #Align product onto reactant before creating images
    minimize_rotation_and_translation(atoms1, atoms2)
    print(f"Loading and aligning inputs complete. Starting NEB optimization with {n_images} images.")

    # 2. Create images (copies of reactant to be interpolated)
    images = [atoms1] + [atoms1.copy() for _ in range(n_images)] + [atoms2]
    # 3. Attach FENNIX calculator to each image
    for image in images[1:-1]:
        image.set_initial_charges(charges)
        image.calc = FENNIXCalculator(model, inputs=inputs, gpu_preprocessing=True)
    
    # 4. Create the NEB images and start the search for the transition state guess
    # stage 1: loose band relaxation
    neb = NEB(images, method='improvedtangent', climb=False)
    neb.interpolate('idpp')  # IDPP:Image Dependent Pair Potential interpolation, essential with topologically different endpoints
    binneb_file = Path(log_file).with_name("neb.trj")
    traj_xyz_file = Path(log_file).with_name("neb.traj.xyz")

    opt = LBFGS(neb, trajectory=str(binneb_file), logfile=log_file)
    print("Starting NEB optimization (stage 1: images relaxation)...")
    opt.run(fmax=fmax_neb, steps=max_steps)

    # 5. Activate climbing image and new instance of LBFGS for climbing image optimization
    # stage 2: same band, CI on, medium tolerance, fresh optimizer, smaller steps
    print("NEB optimization stage 2: climbing image...")
    neb.climb = True
    opt = LBFGS(neb, trajectory=str(binneb_file), logfile=str(log_file), maxstep=0.1)
    opt.run(fmax=fmax_ci, steps=max_steps)

    # 6. Find the highest-energy image
    print("Image relaxation complete. Analyzing energies to find highest energy image...")
    energies = [image.get_potential_energy() for image in images]

    peak_index = energies.index(max(energies))

    print("NEB band profile (per image):")
    print(f"{'image':>6} {'energy (eV)':>14}    role")
    for i, image in enumerate(images):
        e = energies[i]
        if i == 0:
            role = "reactant"
        elif i == len(images) - 1:
            role = "product"
        elif i == peak_index:
            role = "climbing image"
        else:
            role = ""
        print(f"{i:>6} {e:>14.6f}    {role}")

    print(f"Highest energy image: index {peak_index}, "
      f"energy {energies[peak_index]:.6f} eV, "
      f"dE vs reactant = {energies[peak_index] - energies[0]:.6f} eV")

    #6B For a zoom refinement, using the immediate neighbors of the peak image as new endpoints and run a new NEB search with closer images
    if mode == "tight":
        print("Refinement mode: using immediate neighbors of the peak image as new endpoints for a tighter NEB search.")
        lo, hi = images[peak_index-1].copy(), images[peak_index+1].copy()
        zooms = [lo] + [lo.copy() for _ in range(n_images//2)] + [hi]
        # Attach FENNIX calculator to each image
        for zoom in zooms:
            zoom.set_initial_charges(charges)
            zoom.calc = FENNIXCalculator(model, inputs=inputs, gpu_preprocessing=True)
        neb2 = NEB(zooms, method='improvedtangent', climb=True)
        neb2.interpolate('idpp')
        opt2 = LBFGS(neb2, trajectory=str(binneb_file), logfile=str(log_file), maxstep=0.1)
        print("NEB optimization stage 3: zoom refinement...")
        opt2.run(fmax=fmax_ci, steps=max_steps)

        energies2 = [im.get_potential_energy() for im in zooms]
        peak2 = int(np.argmax(energies2[1:-1])) + 1

        print("NEB refinement band profile (per image):")
        print(f"{'image':>6} {'energy (eV)':>14}    role")
        for i, image in enumerate(zooms):
            e = energies2[i]
            fm = np.sqrt((image.get_forces()**2).sum(axis=1).max())
            if i == 0:
                role = "reactant"
            elif i == len(zooms) - 1:
                role = "product"
            elif i == peak_index:
                role = "climbing image"
            else:
                role = ""
            print(f"{i:>6} {e:>14.6f}    {role}")

        print(f"Highest energy image: index {peak2}, "
        f"energy {energies2[peak2]:.6f} eV, "
        f"dE vs reactant = {energies2[peak2] - energies2[0]:.6f} eV")
        ts_guess = zooms[peak2].copy()

    if mode == "loose":
        ts_guess = images[peak_index].copy()

    #7. convert, sanitize and clean up trajectory
    neb_frames = read(str(binneb_file), index=":")
    # extxyz requires string keys; Sella stores non-string keys in atoms.info
    for i, frame in enumerate(neb_frames):
        energy = frame.get_potential_energy()
        frame.calc = None                # drop forces/results from the comment line
        frame.info.clear()              # remove Sella's non-string/garbage keys
        frame.info['step'] = i          # frame number
        frame.info['energy'] = energy   # energy in eV
        #print(f"Frame {i}: Energy = {energy:.6f} eV")

    write(str(traj_xyz_file), neb_frames)
    binneb_file.unlink()

    # 7. Save the transition state guess to an XYZ file
    guess_file = Path(outfile) if outfile else Path(log_file).with_name("ts_guess.xyz")
    print(f"Transition state guess saved to: {guess_file}")
    write(str(guess_file), ts_guess)

    return ts_guess, guess_file
