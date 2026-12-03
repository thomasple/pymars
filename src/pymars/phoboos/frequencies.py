import numpy as np
from pathlib import Path

from ase.atoms import Atoms
from ase.io import read
from ase.vibrations import Vibrations
from ase.units import Bohr

from fennol.ase import FENNIXCalculator
from fennol.models import FENNIX
from fennol.utils.periodic_table import PERIODIC_TABLE_REV_IDX
from pymars.utils import us

def _coerce_atoms(endpoint):
    """Return a copy/read of an endpoint as an ASE ``Atoms`` object.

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


def _reshape_mode(mode, natoms):
    """Reshape a vibrational mode to per-atom Cartesian displacements.

    Parameters
    ----------
    mode : array_like
        Vibrational mode, either flattened or already atom-by-3.
    natoms : int
        Number of atoms in the mode.

    Returns
    -------
    numpy.ndarray, shape (natoms, 3)
        Mode displacement vectors.
    """
    mode = np.asarray(mode, dtype=float)
    if mode.shape == (natoms * 3,):
        mode = mode.reshape(natoms, 3)
    elif mode.shape != (natoms, 3):
        mode = mode.reshape(natoms, 3)
    return mode


def _estimate_reduced_mass(mode, masses):
    """Estimate a mode's effective reduced mass.

    Parameters
    ----------
    mode : array_like, shape (n_atoms, 3)
        Normal-mode displacement vectors.
    masses : array_like, shape (n_atoms,)
        Atomic masses in atomic mass units.

    Returns
    -------
    float
        Estimated reduced mass in atomic mass units, or NaN for a zero mode or
        zero denominator.
    """
    mode = np.asarray(mode, dtype=float)
    norm = np.linalg.norm(mode)
    if norm == 0.0:
        return np.nan
    normalized = mode / norm
    denominator = np.sum((normalized ** 2) / masses[:, None])
    if denominator == 0.0:
        return np.nan
    return 1.0 / denominator


def _force_constant_from_frequency(freq_cm, reduced_mass_amu):
    """Convert a frequency (cm^-1) and reduced mass(amu) to a harmonic force constant(N/m).

    Parameters
    ----------
    freq_cm : float
        Frequency in inverse centimeters.
    reduced_mass_amu : float
        Reduced mass in atomic mass units.

    Returns
    -------
    float
        Force constant in millidynes per angstrom, or NaN if either input is
        non-finite.
    """
    if not np.isfinite(freq_cm) or not np.isfinite(reduced_mass_amu):
        return np.nan
    amu_to_kg = 1.66053906660e-27
    speed_of_light_cm_s = 2.99792458e10
    omega = 2.0 * np.pi * speed_of_light_cm_s * abs(freq_cm)
    force_constant_n_m = reduced_mass_amu * amu_to_kg * omega**2
    return force_constant_n_m * 0.01


def _format_frequency(freq):
    """Represent an imaginary frequency as a negative real wavenumber.

    Parameters
    ----------
    freq : scalar
        Real or complex frequency.

    Returns
    -------
    float
        Real frequency value, with imaginary modes represented negatively.
    """
    freq = np.asarray(freq)
    if np.iscomplexobj(freq):
        real_part = float(np.real(freq))
        imag_part = float(np.imag(freq))
        if np.isclose(imag_part, 0.0):
            return real_part
        if np.isclose(real_part, 0.0):
            return -abs(imag_part)
        return real_part if abs(real_part) >= abs(imag_part) else -abs(imag_part)
    return float(freq)

def _format_frequency2(freq):
    """Format an ASE frequency in cm^-1 for Molden output.

    Imaginary frequencies are represented as negative real values.

    Parameters
    ----------
    freq : scalar
        Real or complex ASE frequency.

    Returns
    -------
    float
        Frequency in inverse centimeters, with imaginary modes negative.

    Raises
    ------
    ValueError
        If the input has significant real and imaginary components.
    """
    freq = complex(freq)
    real_part = freq.real
    imag_part = freq.imag

    if np.isclose(imag_part, 0.0):
        return real_part

    if np.isclose(real_part, 0.0):
        return -abs(imag_part)

    raise ValueError(
        f"Unexpected complex frequency with significant real and "
        f"imaginary parts: {freq}"
    )

def write_molden_freq(filename, atoms, freqs, modes):
    """Write a Molden file containing a molecular geometry and normal modes (cm^-1).

    Imaginary frequencies are represented as negative real values.

    Parameters
    ----------
    filename : str or os.PathLike
        Destination Molden filename.
    atoms : ase.Atoms
        Geometry and atom metadata to serialize.
    freqs : array_like, shape (n_modes,)
        Vibrational frequencies in inverse centimeters.
    modes : array_like, shape (n_modes, n_atoms, 3)
        Normal-mode displacement vectors.

    Returns
    -------
    None
        Writes the Molden file.

    Raises
    ------
    ValueError
        If the number of frequencies and modes differs, or the modes have an
        incompatible shape.
    """
    import numpy as np
    from ase.units import Bohr

    sym = atoms.get_chemical_symbols()
    Z = atoms.get_atomic_numbers()
    pos = atoms.get_positions()

    freqs = np.asarray(freqs)
    modes = np.asarray(modes)

    if len(freqs) != len(modes):
        raise ValueError(
            f"Number of frequencies ({len(freqs)}) does not match "
            f"number of modes ({len(modes)})."
        )

    if modes.shape != (len(freqs), len(atoms), 3):
        raise ValueError(
            f"Unexpected modes shape {modes.shape}; expected "
            f"({len(freqs)}, {len(atoms)}, 3)."
        )

    with open(filename, "w") as f:
        f.write("[Molden Format]\n")
        f.write("[Title]\nPhoBOOS vibrational analysis\n")

        f.write("[Atoms] Angs\n")
        for i, (s, z, (x, y, zc)) in enumerate(zip(sym, Z, pos), 1):
            f.write(
                f"{s:2s} {i:5d} {z:3d} "
                f"{x:14.8f} {y:14.8f} {zc:14.8f}\n"
            )

        f.write("[FREQ]\n")
        for freq in freqs:
            f.write(f"{_format_frequency2(freq):14.4f}\n")

        f.write("[FR-COORD]\n")
        for s, (x, y, zc) in zip(sym, pos / Bohr):
            f.write(f"{s:2s} {x:14.8f} {y:14.8f} {zc:14.8f}\n")

        f.write("[FR-NORM-COORD]\n")
        for i, mode in enumerate(modes, 1):
            f.write(f"vibration {i}\n")
            for dx, dy, dz in mode:
                f.write(f"{dx:14.8f} {dy:14.8f} {dz:14.8f}\n")

def _format_report(atoms, vib, energy_conv):
    """Format frequencies, mode energies, reduced masses, and displacements.

    Parameters
    ----------
    atoms : ase.Atoms
        Geometry whose masses and atomic numbers label the modes.
    vib : ase.vibrations.Vibrations
        Completed ASE vibrational calculation.
    energy_conv : float
        Conversion factor from ASE vibrational energies in eV to kcal/mol.

    Returns
    -------
    str
        Multiline vibrational analysis report.
    """
    freqs = np.asarray([_format_frequency2(freq) for freq in vib.get_frequencies()], dtype=float)
    energies = np.asarray(vib.get_energies(), dtype=float)
    energies_kcalmol = energies * energy_conv
    masses = np.asarray(atoms.get_masses(), dtype=float)
    atomic_numbers = atoms.get_atomic_numbers()
    natoms = len(atoms)

    modes = []
    reduced_masses = []
    force_constants = []
    for index, freq in enumerate(freqs):
        mode = _reshape_mode(vib.get_mode(index), natoms)
        modes.append(mode)
        reduced_mass = _estimate_reduced_mass(mode, masses)
        reduced_masses.append(reduced_mass)
        force_constants.append(_force_constant_from_frequency(freq, reduced_mass))

    lines = []
    lines.append("\n Vibrational mode energies")
    lines.append("  Mode       eV           kcal/mol")
    for index, (energy_ev, energy_kcalmol) in enumerate(zip(energies, energies_kcalmol), start=1):
        lines.append(f"{index:6d}{energy_ev:13.6f}{energy_kcalmol:15.6f}")

    lines.append("\n Vibrational frequencies:")
    for index, freq in enumerate(freqs, start=1):
        lines.append(f"{index:6d}: {freq:12.4f} cm^-1")
    
    lines.append("\n Harmonic vibrational analysis\n")


    for start in range(0, len(freqs), 3):
        block = list(range(start, min(start + 3, len(freqs))))
        lines.append("".join(f"{mode_index + 1:>22d}" for mode_index in block))
        lines.append("".join(f"{'A':>22s}" for _ in block))
        lines.append(" Frequencies --" + "".join(f"{freqs[mode_index]:>22.4f}" for mode_index in block))
        lines.append(" Red. masses --" + "".join(f"{reduced_masses[mode_index]:>22.4f}" for mode_index in block))
        lines.append(" Frc consts  --" + "".join(f"{force_constants[mode_index]:>22.4f}" for mode_index in block))
        mode_header = ["  Atom  AN"]
        for _ in block:
            mode_header.append("      X      Y      Z")
        lines.append("".join(mode_header))
        for atom_index in range(natoms):
            row = f"{atom_index + 1:6d}{atomic_numbers[atom_index]:4d}"
            for mode_index in block:
                x, y, z = modes[mode_index][atom_index]
                row += f"{x:9.2f}{y:7.2f}{z:7.2f}"
            lines.append(row)
        lines.append("")

    return "\n".join(lines)

def run_freq(xyz_file, model_file, outfile=None, total_charge=0):
    """Run harmonic vibrational analysis for a geometry with a FeNNIX model.

    The structure is centered and aligned with its principal axes before ASE
    finite-difference vibrations are evaluated. The report is printed, and a
    Molden file is written beside the geometry.

    Parameters
    ----------
    xyz_file : str or os.PathLike
        Path to the input XYZ geometry.
    model_file : str or os.PathLike
        Path to the FeNNIX model file.
    outfile : str or os.PathLike, optional
        Optional path at which to write the text report.
    total_charge : int, optional
        Total molecular charge. Defaults to zero.

    Returns
    -------
    None
        Prints the report and writes the Molden file; if ``outfile`` is given,
        also writes the report there.
    """
    import numpy as np
    
    atoms = _coerce_atoms(xyz_file)
    if isinstance(xyz_file, Atoms):
        print(f"Using ASE Atoms object with {len(atoms)} atoms for frequencies calculation.")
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

    # Center the coordinates at the center of mass
    atoms.set_positions(atoms.get_positions() - atoms.get_center_of_mass())

    # Align the principal axes of inertia with the coordinate axes by rotating into the principal-axes frame
    I, axes = atoms.get_moments_of_inertia(vectors=True)     # axes: rows = principal axes
    if np.linalg.det(axes) < 0:                              # avoid an improper rotation (mirror image)
        axes[2] *= -1
    atoms.set_positions(atoms.get_positions() @ axes.T)

    # Load the FENNIX model
    model_file = Path(model_file)
    assert model_file.exists(), f"Model file {model_file} does not exist"
    model = FENNIX.load(model_file, use_atom_padding=False)
    #convert = au.KCALPERMOL / model.Ha_to_model_energy 

    # Energy unit conversion: ase outputs in eV, convert to kcal/mol
    energy_conv = us.KCALPERMOL / us.EV
    atoms.calc = FENNIXCalculator(model, inputs=inputs, gpu_preprocessing=True)
    #print(f"#DEBUG: Energy and max force before vibrational analysis: {atoms.get_potential_energy() * energy_conv:.6f} kcal/mol, max force = {np.abs(atoms.get_forces()).max() * energy_conv:.6f} kcal/mol/Å")

    vib = Vibrations(atoms)
    vib.run()
    report = _format_report(atoms, vib, energy_conv)
    base = Path(xyz_file).stem
    molden_path = Path(Path(xyz_file).parent, f"{base}.molden")
    #print(f"#DEBUG: filename: molden_path = {molden_path}")
    write_molden_freq(molden_path, atoms, vib.get_frequencies(), [vib.get_mode(i) for i in range(len(vib.get_frequencies()))])
    vib.clean()
    vibdir = Path(vib.name)
    if vibdir.is_dir():
        for f in vibdir.iterdir():
            f.unlink()
        vibdir.rmdir()
    print(report)
    if outfile is not None:
        outfile_path = Path(outfile)
        outfile_path.write_text(report)
    print("\nPhoBOOS vibrational frequency calculation completed successfully.")

    #Debug scan
    #import numpy as np
    #mode = vib.get_mode(0)                 # most imaginary mode
    #mode /= np.linalg.norm(mode)
    #X0 = atoms.get_positions().copy()
    #for s in np.linspace(-0.6, 0.6, 13):
    #    atoms.set_positions(X0 + s * mode)
    #    print(f"{s:+.2f}  {atoms.get_potential_energy():.5f}")
    #atoms.set_positions(X0)