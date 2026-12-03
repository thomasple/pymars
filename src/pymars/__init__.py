import argparse
import glob
import yaml
import numpy as np
import os
import sys
import time
import re
import shutil
import platform
from importlib.metadata import version, PackageNotFoundError
try:
    __version__ = version("pymars")
except PackageNotFoundError:
    __version__ = "unknown"

from .utils import _Tee
__all__ = []


def _next_indexed_path(path):
    """Return the path a NEW run should write to for a file that must not be
    overwritten by successive batch runs in the same directory.

    Parameters
    ----------
    path : str or os.PathLike
        Desired unindexed output path.

    Returns
    -------
    path-like
        The original path on a first run, or the next available indexed path.

    Rule:
      - If neither the plain (unindexed) file nor any '<root>_N<ext>' indexed
        variant exists yet: return the plain path unchanged (first run).
      - If the plain file exists but no indexed variant exists yet: rename
        the plain file to '<root>_0<ext>' (demoting it to history), then
        return '<root>_1<ext>' for the new run to write to.
      - If one or more indexed variants already exist: leave all existing
        files (plain or indexed) untouched, and return '<root>_{max+1}<ext>'
        for the new run to write to.

    The plain/unindexed name is therefore only ever used for the very first
    run; once any collision has occurred, it is never reused, and indexed
    files are frozen history (never auto-loaded or overwritten).
    """
    root, ext = os.path.splitext(path)
    directory = os.path.dirname(root) or "."
    base_root = os.path.basename(root)

    pattern = re.compile(rf"^{re.escape(base_root)}_(\d+){re.escape(ext)}$")
    existing_indices = []
    if os.path.isdir(directory):
        for name in os.listdir(directory):
            m = pattern.match(name)
            if m:
                existing_indices.append(int(m.group(1)))

    plain_exists = os.path.isfile(path)

    if not plain_exists and not existing_indices:
        # First run: nothing to protect.
        return path

    if plain_exists and not existing_indices:
        # Demote the existing plain file to index 0, new run takes index 1.
        demoted_path = os.path.join(directory, f"{base_root}_0{ext}")
        shutil.move(path, demoted_path)
        return os.path.join(directory, f"{base_root}_1{ext}")

    # Indexed variants already exist: new run claims the next free index.
    next_index = max(existing_indices) + 1
    return os.path.join(directory, f"{base_root}_{next_index}{ext}")


def _pick_last_created_candidate(candidates, base_name):
    """Pick the newest relevant file for a configured output basename.

    Rule: if a plain file exists, keep it; otherwise choose the highest indexed
    variant. This matches the policy of preferring the most recent output while
    still preserving the base name for the next run.

    Parameters
    ----------
    candidates : sequence of str
        Candidate output paths.
    base_name : str
        Configured output basename used to identify indexed variants.

    Returns
    -------
    str or None
        The plain path, highest-indexed path, last candidate when no indexed
        name matches, or ``None`` if there are no candidates.
    """
    if not candidates:
        return None

    plain = [p for p in candidates if os.path.basename(p) == base_name]
    if plain:
        return plain[-1]

    indexed = []
    root, ext = os.path.splitext(base_name)
    pattern = re.compile(rf"^{re.escape(root)}_(\d+){re.escape(ext)}$")
    for p in candidates:
        name = os.path.basename(p)
        m = pattern.match(name)
        if m:
            indexed.append((int(m.group(1)), p))

    if indexed:
        return max(indexed, key=lambda item: item[0])[1]

    return candidates[-1]


def _archive_previous_batch_outputs(input_file, cwd=None, simulation_parameters=None):
    """Archive stale run artifacts before a new batch writes to the working directory.

    The intended policy is:
      - any stale trajectory file in the CWD is moved into the next SIMxxxxx folder;
      - non-traj XYZ files are copied rather than moved (typically the starting geometry);
      - configured .out files are copied into the archive folder, while keeping the
        root file in place for the incoming run to overwrite/append as needed;
      - the input YAML is copied into the archive folder;
      - if a trajectory file is present but no matching output file is found for the
        configured outputs, raise an error.

    Parameters
    ----------
    input_file : str or os.PathLike
        YAML file used to launch the new run.
    cwd : str or os.PathLike, optional
        Directory to scan for stale artifacts. Defaults to the current directory.
    simulation_parameters : mapping, optional
        Parsed YAML configuration. If omitted, it is loaded from ``input_file``.

    Returns
    -------
    None
        Creates an archive folder and moves/copies matching artifacts when found.

    Raises
    ------
    RuntimeError
        If a stale trajectory exists but no matching configured energy or
        summary output is available to archive with it.
    """
    cwd = cwd or os.getcwd()
    if simulation_parameters is None:
        with open(input_file, "r", encoding="utf-8") as handle:
            simulation_parameters = yaml.safe_load(handle) or {}

    output_details = simulation_parameters.get("output_details", {}) or {}
    if not isinstance(output_details, dict):
        output_details = {}

    def _configured_out_paths():
        names = []
        for key in ("energies_file", "summary_file"):
            value = output_details.get(key)
            if value:
                names.append(str(value))
        return names

    def _matches_output_pattern(path, base_name):
        root, ext = os.path.splitext(os.path.basename(base_name))
        if os.path.basename(path) == os.path.basename(base_name):
            return True
        pattern = re.compile(rf"^{re.escape(root)}_(\d+){re.escape(ext)}$")
        return bool(pattern.match(os.path.basename(path)))

    def _list_matching_files(pattern_name):
        if pattern_name is None:
            return []
        base_name = os.path.basename(str(pattern_name))
        matches = []
        for name in os.listdir(cwd):
            if _matches_output_pattern(name, base_name):
                full = os.path.join(cwd, name)
                if os.path.isfile(full):
                    matches.append(full)
        return matches

    def _next_sim_dir():
        existing = []
        for name in os.listdir(cwd):
            m = re.fullmatch(r"SIM(\d{5})", name)
            if m and os.path.isdir(os.path.join(cwd, name)):
                existing.append(int(m.group(1)))
        start = (max(existing) + 1) if existing else 0
        return os.path.join(cwd, f"SIM{start:05d}")

    trajectory_name = output_details.get("trajectory_file")
    trajectory_exists = False
    traj_candidates = []
    if trajectory_name and str(trajectory_name).lower() != "none":
        traj_base = os.path.basename(str(trajectory_name))
        traj_pattern = re.compile(rf"^{re.escape(os.path.splitext(traj_base)[0])}(?:_\d+)?{re.escape(os.path.splitext(traj_base)[1])}$")
        for name in os.listdir(cwd):
            if traj_pattern.match(name) and os.path.isfile(os.path.join(cwd, name)):
                traj_candidates.append(os.path.join(cwd, name))
        trajectory_exists = bool(traj_candidates)

    output_names = _configured_out_paths()
    selected_outs = []
    for name in output_names:
        matches = _list_matching_files(name)
        if matches:
            selected = _pick_last_created_candidate(matches, os.path.basename(name))
            if selected is not None:
                selected_outs.append(selected)

    if trajectory_exists and not selected_outs:
        raise RuntimeError(
            f"Mixed stale batch state detected: a trajectory file was found in '{cwd}' "
            f"but no matching .out output files were found for the configured outputs "
            f"({', '.join(output_names) if output_names else 'none'}). Please archive or delete the old run before starting a new batch."
        )

    if not trajectory_exists and not selected_outs:
        return

    sim_dir = _next_sim_dir()
    os.makedirs(sim_dir, exist_ok=True)

    archived = []

    # Move stale trajectories into the SIM folder so they do not remain in the CWD.
    for traj_path in traj_candidates:
        dst = os.path.join(sim_dir, os.path.basename(traj_path))
        if os.path.exists(dst):
            os.remove(dst)
        shutil.move(traj_path, dst)
        archived.append(os.path.basename(traj_path))

    # Copy the selected .out files into the SIM folder, but leave the originals in place
    # so the next run can continue to write using the configured output names.
    for out_path in selected_outs:
        dst = os.path.join(sim_dir, os.path.basename(out_path))
        if os.path.exists(dst):
            os.remove(dst)
        shutil.copy2(out_path, dst)
        archived.append(os.path.basename(out_path))

    # Copy any non-traj XYZ files (usually the starting geometry) without moving them.
    for name in os.listdir(cwd):
        if not name.lower().endswith(".xyz"):
            continue
        if "traj" in name.lower():
            continue
        full = os.path.join(cwd, name)
        if not os.path.isfile(full):
            continue
        if name in {os.path.basename(p) for p in archived}:
            continue
        dst = os.path.join(sim_dir, name)
        if not os.path.exists(dst):
            shutil.copy2(full, dst)

    # Copy the input YAML used to launch the new batch so the archived run is reproducible.
    if os.path.exists(input_file):
        shutil.copy2(input_file, os.path.join(sim_dir, os.path.basename(input_file)))

    if trajectory_exists:
        print(f"# Archived stale trajectory outputs in {sim_dir}")


def print_version_info() -> None:
    """Print PyMARS, Python, dependency, and host-device version information.

    Parameters
    ----------
    None

    Returns
    -------
    None
        Information is written to standard output.
    """
    import sys
    import platform
    from importlib.metadata import version as pkg_version, PackageNotFoundError

    # --- pymars ---
    try:
        pymars_ver = pkg_version("pymars")
    except PackageNotFoundError:
        pymars_ver = "unknown"
    install_path = os.path.dirname(os.path.abspath(__file__))

    # --- Python ---
    python_ver = sys.version.replace("\n", " ")

    # --- numpy ---
    try:
        import numpy as np
        numpy_ver = np.__version__
    except ImportError:
        numpy_ver = "not installed"

    # --- scipy ---
    try:
        import scipy
        scipy_ver = scipy.__version__
    except ImportError:
        scipy_ver = "not installed"

    # --- jax ---
    try:
        import jax
        jax_ver = jax.__version__
    except ImportError:
        jax_ver = "not installed"

    # --- Hardware: OS/platform ---
    os_info = platform.platform()
    cpu_info = platform.processor() or platform.machine()
    cpu_count_physical = os.cpu_count()  # logical cores

    # --- Hardware: RAM ---
    try:
        import psutil
        ram_gb = psutil.virtual_memory().total / (1024 ** 3)
        ram_str = f"{ram_gb:.1f} GB"
    except ImportError:
        ram_str = "unknown (install psutil)"

    # --- Hardware: GPU via JAX ---
    gpu_str = "none detected"
    try:
        import jax
        gpu_devices = [d for d in jax.devices() if d.platform != "cpu"]
        if gpu_devices:
            gpu_str = ", ".join(str(d) for d in gpu_devices)
        else:
            gpu_str = "none (JAX sees CPU only)"
    except Exception:
        gpu_str = "unknown (JAX unavailable)"

    print(f"pymars version   : {pymars_ver}")
    print(f"installation path: {install_path}")
    print(f"")
    print(f"Python           : {python_ver}")
    print(f"numpy            : {numpy_ver}")
    print(f"scipy            : {scipy_ver}")
    print(f"jax              : {jax_ver}")
    print(f"")
    print(f"OS/platform      : {os_info}")
    print(f"CPU              : {cpu_info} ({cpu_count_physical} logical cores)")
    print(f"RAM              : {ram_str}")
    print(f"GPU              : {gpu_str}")

def main() -> None:
    """Run the PyMARS command-line program.

    Reads the input YAML named in ``sys.argv``, configures the execution
    environment, initializes and runs the molecular dynamics simulation, and
    writes trajectory and restart outputs. The ``--version`` and ``--test``
    options are handled before parsing a simulation input.

    Parameters
    ----------
    None

    Returns
    -------
    None
        Normal execution completes without a return value. CLI options and
        failures may terminate via :func:`sys.exit`.
    """
    # Handle --version early, before argparse demands input_file
    if "--version" in sys.argv:
        print_version_info()
        sys.exit(0)
    elif "--test" in sys.argv:
        import subprocess
        #"Run the project test suite and print results to the terminal."
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        print(f"# Running PyMARS test suite from: {project_root}")
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=project_root,
            check=False,
        )
        print(f"# Test suite completed with return code: {result.returncode}")
        print(f"# Note: return code 0 indicates all tests passed; non-zero indicates failures.")
        sys.exit(result.returncode)
        
    parser = argparse.ArgumentParser(
        description="pymars: A molecular collision simulation package"
    )
    parser.add_argument(
        "input_file", type=str, help="Path to the input configuration file"
    )
    args = parser.parse_args()

    with open(args.input_file, "r") as f:
        simulation_parameters = yaml.safe_load(f)

    _archive_previous_batch_outputs(args.input_file, os.getcwd(), simulation_parameters)

    early_output_params = simulation_parameters.get("output_details", {})
    verbose = bool(early_output_params.get("verbose", False))
    
    def _vprint(*args, **kwargs):
        if verbose:
            print(*args, **kwargs)
    
    # --- Set up internal logging to <prefix>.out as early as possible, so that
    # essentially all terminal output (starting with the very first print below)
    # is also captured to disk, without requiring the user to redirect manually.
    # <prefix> is derived from input_parameters.initial_geometry (e.g. "aspirin.xyz"
    # -> "aspirin.out"), falling back to "traj.out" if no geometry is configured.
    # For batch_size > 1, successive runs in the same directory get this log file
    # protected from being overwritten via the same indexing scheme used for the
    # restart and dyn.init files below (first run: plain name; subsequent runs:
    # the old file is demoted to _0 and new runs claim the next free _N).
    input_yaml_dir = os.path.dirname(os.path.abspath(args.input_file))
    _early_calc_params = simulation_parameters.get("calculation_parameters", simulation_parameters)
    _early_input_params = simulation_parameters.get("input_parameters", {})
    _early_general_params = simulation_parameters.get("general_parameters", simulation_parameters)
    _early_initial_xyz = _early_input_params.get("initial_geometry", None)
    if _early_initial_xyz:
        _log_prefix = os.path.splitext(os.path.basename(_early_initial_xyz))[0]
    else:
        _log_prefix = "traj"
    _early_batch_size = int(_early_general_params.get("batch_size", 1))

    log_file_path = os.path.join(input_yaml_dir, f"{_log_prefix}.out")
    if _early_batch_size > 1:
        log_file_path = _next_indexed_path(log_file_path)
    _log_fh = open(log_file_path, "a")
    sys.stdout = _Tee(sys.__stdout__, _log_fh)
    sys.stderr = _Tee(sys.__stderr__, _log_fh)
    _vprint(f"# Logging terminal output to: {log_file_path}")

    # Print installed package path (directory containing this __init__.py module).
    _vprint(f"# Installation path: {os.path.dirname(os.path.abspath(__file__))}")
    # Print execution folder (working directory where the command is run, which may differ from installation path).
    print(f"# Running from folder: {os.getcwd()}")

    # Set FENNOL_MODULES_PATH BEFORE any fennol imports
    # This must be done before importing utils (which imports fennol) and md (which imports fennol)
    calc_params = simulation_parameters.get("calculation_parameters", simulation_parameters)
    model_file = calc_params.get("model", calc_params.get("model_file", None))
    if model_file:
        from pathlib import Path
        model_path = Path(model_file).resolve()
        if model_path.exists():
            model_dir = str(model_path.parent)
            os.environ['FENNOL_MODULES_PATH'] = model_dir

    # --- Restart logic: determine restart file name ---
    input_params = simulation_parameters.get("input_parameters", {})
    initial_xyz = input_params.get("initial_geometry", None)
    if initial_xyz is not None:
        base_xyz = os.path.basename(initial_xyz)
        restart_file_name = os.path.splitext(base_xyz)[0] + ".dyn.restart"
    else:
        restart_file_name = "traj.dyn.restart"
    restart_traj = bool(calc_params.get("restart_traj", False))

    # Determine restart file path: place the restart file next to the input YAML
    restart_file = os.path.join(input_yaml_dir, restart_file_name)
    # Also show the name of the restart file
    # (useful when working directories or folder names change)
    _vprint(f"# Restart file will be: {restart_file_name}.npz")

    # Note: postpone importing fennol/.utils (which may import jax) until after
    # we've set CUDA_VISIBLE_DEVICES and configured JAX so device detection
    # happens with the intended environment. See below where these imports
    # are performed after importing jax.

   # Set the device
    if "MARS_DEVICE" in os.environ:
        device = os.environ["MARS_DEVICE"].lower()
        _vprint(f"# Setting device from env MARS_DEVICE={device}")
    else:
        # prefer calculation_parameters.device if present
        device = calc_params.get("device", simulation_parameters.get("device", "cpu")).lower()
        """@keyword[fennol_md] device
        Computation device. Options: 'cpu', 'cuda:N', 'gpu:N' where N is device number.
        Default: 'cpu'
        """
    
        # CRITICAL: Set CUDA_VISIBLE_DEVICES BEFORE importing jax
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # No GPUs
        print("# Using CPU for computations")
    elif device.startswith("cuda") or device.startswith("gpu"):
        # Extract GPU index (e.g. "cuda:1" -> "1")
        if ":" in device:
            gpu_index = device.split(":", 1)[1]
        else:
            gpu_index = "0"

        try:
            requested_gpu_index = int(gpu_index)
        except ValueError as exc:
            raise RuntimeError(
                f"Invalid GPU index '{gpu_index}' in MARS_DEVICE={device!r}; expected a non-negative integer."
            ) from exc

        if requested_gpu_index < 0:
            raise RuntimeError(
                f"Invalid GPU index '{requested_gpu_index}' in MARS_DEVICE={device!r}; expected a non-negative integer."
            )

        # Probe the currently visible GPU count before remapping CUDA_VISIBLE_DEVICES.
        # This lets us fail fast with a clear error when the requested index does not exist.
        import subprocess

        try:
            gpu_probe = subprocess.run(
                [sys.executable, "-c", "import jax; print(sum(d.platform != 'cpu' for d in jax.devices()))"],
                capture_output=True,
                text=True,
                check=True,
            )
            available_gpu_count = int(gpu_probe.stdout.strip() or "0")
        except Exception:
            available_gpu_count = None

        if available_gpu_count is not None and requested_gpu_index >= available_gpu_count:
            raise RuntimeError(
                f"Requested GPU index {requested_gpu_index} is not available; only {available_gpu_count} GPU(s) are visible."
            )
        
        # Make ONLY this physical GPU visible to the entire process
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_index
        #print(f"# Set CUDA_VISIBLE_DEVICES={gpu_index}")
        _vprint(f"# Using GPU {gpu_index}")
        simulation_parameters["torch_device"] = "cuda:0"  # Always cuda:0 within visible set
        device = "gpu"

    #Verbose print of initial geometry
    _vprint(f"# Using initial geometry: {initial_xyz}")

    # Now import jax (AFTER environment is set)
    import jax
    import jax.numpy as jnp

    # Configure JAX (always use first/only visible device)
    if device == "cpu":
        jax.config.update("jax_platforms", "cpu")
    elif device == "gpu":
        jax.config.update("jax_platforms", "")
        jax.config.update("jax_cuda_visible_devices", "0")  # First visible GPU

    # Select the first device (should be the one exposed by CUDA_VISIBLE_DEVICES)
    try:
        _device = jax.devices()[0]
    except RuntimeError as e:
        print(f"# Error initializing JAX device: {e}")
        print("# Exiting due to device initialization failure.")
        print("# Detailed error information:")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    jax.config.update("jax_default_device", _device)
    jax.config.update("jax_default_matmul_precision", "highest")
 
    # Debug prints to help diagnose device selection issues
    #print(f"# CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    #try:
    #    print(f"# jax.devices(): {jax.devices()}")
    #except Exception as e:
    #    print(f"# Error listing jax.devices(): {e}")
    # Print a concise message showing which device will be used for computations
    used_dev = simulation_parameters.get("torch_device", None)
    if used_dev is None:
        # fallback to JAX's detected device
        used_dev = str(_device)
    #print(f"# Using device: {used_dev}")

    # Now it's safe to import fennol utilities and convert units because
    # JAX has been imported and configured with the intended device.
    from fennol.utils.input_parser import convert_dict_units
    from .utils import us
    simulation_parameters = convert_dict_units(simulation_parameters, us)
    
    ### Set per-trajectory seeds for reproducibility / stochastic initialization
    general_params = simulation_parameters.get("general_parameters", simulation_parameters)
    batch_size_cfg = int(general_params.get("batch_size", 1))
    if batch_size_cfg < 1:
        raise ValueError(f"general_parameters.batch_size must be >= 1, got {batch_size_cfg}")

    seed_cfg = general_params.get("seed", None)
    _seed_rng = np.random.default_rng()
    user_provided_seed_list = False

    # Keep user-facing input key as `seed`.
    # Accepted forms:
    # - batch_size > 1: list/tuple/ndarray of seeds OR comma-separated string "1,2,3"
    # - batch_size == 1: scalar seed value (int-like) is used directly
    # Fallback behavior:
    # - batch_size > 1 and seed missing/scalar/non-list -> random per-trajectory seeds
    # - batch_size == 1 and seed missing -> one random seed
    if isinstance(seed_cfg, str) and "," in seed_cfg and batch_size_cfg > 1:
        parsed = [p.strip() for p in seed_cfg.split(",") if p.strip() != ""]
        trajectory_seeds = [int(p) for p in parsed]
        user_provided_seed_list = True
    elif isinstance(seed_cfg, (list, tuple, np.ndarray)):
        trajectory_seeds = [int(s) for s in seed_cfg]
        user_provided_seed_list = True
    elif batch_size_cfg == 1 and seed_cfg is not None:
        # Single-trajectory run: keep scalar seed exactly as provided.
        trajectory_seeds = [int(seed_cfg)]
    else:
        if batch_size_cfg > 1 and seed_cfg is not None:
            print(
                "# WARNING: general_parameters.seed is a scalar while batch_size > 1. "
                "Scalar seed is ignored in batch mode; generating random unique per-trajectory seeds instead. "
                "Provide a list (or comma-separated values) with one seed per trajectory to use custom seeds."
            )
        trajectory_seeds = [
            int(x) for x in _seed_rng.integers(0, 2**32 - 1, size=batch_size_cfg, dtype=np.uint32)
        ]

    if len(trajectory_seeds) != batch_size_cfg:
        raise ValueError(
            f"general_parameters.seed provides {len(trajectory_seeds)} value(s), "
            f"but batch_size is {batch_size_cfg}. Provide one seed per trajectory."
        )

    # For batch runs, enforce unique seeds across trajectories.
    # - user-provided lists with duplicates: fail fast with clear message
    # - randomly generated seeds with duplicates: replace duplicates with new unique seeds
    if batch_size_cfg > 1:
        if user_provided_seed_list and len(set(trajectory_seeds)) != len(trajectory_seeds):
            raise ValueError("same seed repeated, ensure all seeds are unique")

        if not user_provided_seed_list:
            seen = set()
            for i, s in enumerate(trajectory_seeds):
                while s in seen:
                    s = int(_seed_rng.integers(0, 2**32 - 1, dtype=np.uint32))
                trajectory_seeds[i] = s
                seen.add(s)

    _vprint("# Per-trajectory seeds:")
    _vprint(f"# {'trajectory':>10} {'seed':>12}")
    for i, s in enumerate(trajectory_seeds):
        _vprint(f"# {i:>10d} {int(s):>12d}")

    # Reproducibility metadata: runtime versions and hardware/platform details.
    # Useful to record alongside seed list for scientific reproducibility.
    try:
        import scipy
        scipy_version = scipy.__version__
    except Exception:
        scipy_version = "unavailable"

    _vprint(f"# NumPy version: {np.__version__}")
    _vprint(f"# SciPy version: {scipy_version}")
    print(f"# PyMARS version: {__version__}")  
    _vprint(
        "# Hardware: "
        f"{platform.system()} {platform.release()} | "
        f"{platform.machine()} | "
        f"processor={platform.processor() or 'unknown'}"
    )

    # Pass resolved per-trajectory seeds to md initialization code.
    if "general_parameters" in simulation_parameters and isinstance(simulation_parameters["general_parameters"], dict):
        simulation_parameters["general_parameters"]["seed_list"] = trajectory_seeds
    else:
        simulation_parameters["seed_list"] = trajectory_seeds
    
    ### Set precision (double precision / float64)
    calc_params = simulation_parameters.get("calculation_parameters", simulation_parameters)
    enable_x64 = calc_params.get("double_precision", False)
    jax.config.update("jax_enable_x64", enable_x64)
    if enable_x64:
        _vprint("# Using double precision (float64)")
    else:
        _vprint("# Using single precision (float32)")

    # Import md module AFTER setting FENNOL_MODULES_PATH
    from .md import initialize_collision_simulation
    system = initialize_collision_simulation(simulation_parameters, verbose=verbose)

    integrate = system["integrate"]
    # Default: start from initial configuration
    coordinates = system["coordinates"]
    velocities = system["velocities"]
    accelerations = system["accelerations"]
    charges = system.get("charges", None)
    species = system["species"]
    masses = system["masses"]
    batch_size = system["batch_size"]
    start_step = 0

    # If restart_traj is true, try to locate a restart file. numpy.savez
    # appends a .npz extension if it is not present, so check both
    # '<prefix>.dyn.restart' and '<prefix>.dyn.restart.npz'.
    if restart_traj:
        candidates = [restart_file, restart_file + ".npz"]
        found = None
        for p in candidates:
            if os.path.exists(p):
                found = p
                break
        if found is not None:
            print(f"# Restarting trajectory from {found}")
            arr = np.load(found)
            coordinates = arr["coordinates"]
            velocities = arr["velocities"]
            accelerations = arr["accelerations"]
            if "step" in arr:
                start_step = int(arr["step"])
            else:
                start_step = 0
        else:
            print(f"# restart_traj is True but no restart file found among: {candidates}; starting from initial configuration.")

    # --- Initial-state replay/save (dyn.init) ---
    # If restart_traj is False and dyn.init is present, load it to reproduce the exact initial conditions.
    # For batch runs, batchdyn.init serves the same purpose and stores all trajectories.
    def _npz_path(path):
        return path if path.endswith(".npz") else path + ".npz"

    def _normalize_init_array(arr, batch_size, name):
        """Normalize a saved initial-state array to batched shape.

        Parameters
        ----------
        arr : array_like
            Saved coordinates, velocities, or accelerations.
        batch_size : int
            Required number of trajectories.
        name : str
            Array name included in validation errors.

        Returns
        -------
        numpy.ndarray, shape (batch_size, n_particles, 3)
            Input array with a leading batch dimension added for a single
            trajectory when needed.

        Raises
        ------
        ValueError
            If the array rank or batch dimension is incompatible.
        """
        arr = np.asarray(arr)
        if arr.ndim == 2:
            if batch_size == 1:
                return arr[None, :, :]
            raise ValueError(
                f"Loaded {name} has shape {arr.shape} but batch_size is {batch_size}; "
                "expected a batched array with shape (batch_size, N, 3)."
            )
        if arr.ndim == 3:
            if arr.shape[0] != batch_size:
                raise ValueError(
                    f"Loaded {name} batch dimension {arr.shape[0]} does not match batch_size={batch_size}."
                )
            return arr
        raise ValueError(
            f"Loaded {name} has unexpected shape {arr.shape}; expected (N, 3) or (batch_size, N, 3)."
        )

    init_prefix = os.path.splitext(os.path.basename(initial_xyz))[0] if initial_xyz else "traj"
    single_init_base = os.path.join(input_yaml_dir, f"{init_prefix}.dyn.init")
    batch_init_base = os.path.join(os.getcwd(), f"{init_prefix}.batchdyn.init")

    # Allow gating initial-state saving via input flag (default True for backward compatibility).
    save_initial = bool(calc_params.get("save_initial", True))
    start_from_init = bool(calc_params.get("start_from_init", False))

    if start_from_init and not restart_traj:
        if batch_size == 1:
            single_init_file = _npz_path(single_init_base)
            if os.path.exists(single_init_file):
                print(f"# Loading initial state from {single_init_file}")
                arr = np.load(single_init_file)
                coordinates = _normalize_init_array(arr["coordinates"], batch_size, "coordinates")
                velocities = _normalize_init_array(arr["velocities"], batch_size, "velocities")
                accelerations = _normalize_init_array(arr["accelerations"], batch_size, "accelerations")
                start_step = 0
        else:
            batch_init_file = _npz_path(batch_init_base)
            if os.path.exists(batch_init_file):
                print(f"# Loading batch initial state from {batch_init_file}")
                arr = np.load(batch_init_file)
                coordinates = _normalize_init_array(arr["coordinates"], batch_size, "coordinates")
                velocities = _normalize_init_array(arr["velocities"], batch_size, "velocities")
                accelerations = _normalize_init_array(arr["accelerations"], batch_size, "accelerations")
                start_step = 0
    elif not start_from_init:
        _vprint("# start_from_init is false; generating initial conditions from input seeds and batch size.")

    # Capture the exact initial state for reproducibility files.
    init_coords = np.asarray(coordinates)
    init_vels = np.asarray(velocities)
    init_accs = np.asarray(accelerations)

    # Save init-state files for reproducibility.
    if save_initial:
        if batch_size == 1:
            single_init_file = _npz_path(single_init_base)
            np.savez(single_init_file, coordinates=init_coords, velocities=init_vels, accelerations=init_accs)
            _vprint(f"# Saved initial state to {single_init_file}")
        else:
            batch_init_file = _npz_path(batch_init_base)
            # Keep the canonical unindexed name for the latest init-state file.
            # If it already exists, archive it to the next free indexed name first.
            if os.path.exists(batch_init_file):
                archived = _next_indexed_path(batch_init_file)
                # _next_indexed_path only moves the plain file in the "no indexed variants" case.
                if os.path.exists(batch_init_file):
                    shutil.move(batch_init_file, archived)
            np.savez(batch_init_file, coordinates=init_coords, velocities=init_vels, accelerations=init_accs)
            _vprint(f"# Saved batch initial state to {batch_init_file}")
    
    # Convert atomic numbers to element symbols for trajectory output
    from ase.data import chemical_symbols
    element_symbols = [chemical_symbols[z] for z in species]

    # Extract nested parameters or use legacy flat format
    general_params = simulation_parameters.get("general_parameters", simulation_parameters)
    dynamic_params = simulation_parameters.get("dynamic_parameters", simulation_parameters)
    output_params = simulation_parameters.get("output_details", simulation_parameters)
    
    # Get simulation time parameters
    dt = system["dt"]  # ps
    dt_fs = dt * 1000.0  # Convert dt from ps to fs
    if "step_dyn" in dynamic_params:
        n_steps = int(dynamic_params["step_dyn"])
        simulation_time = n_steps * dt
    elif "simulation_time" in simulation_parameters:
        simulation_time = simulation_parameters["simulation_time"]  # ps
        n_steps = round(simulation_time / dt)
        simulation_time = n_steps * dt  # adjust to exact number of steps
    else:
        raise ValueError("Either step_dyn or simulation_time must be specified")
    
    print(f"# Running simulation for {simulation_time} ps ({n_steps} steps of {dt_fs} fs)")

    # Get output parameters
    save_steps = general_params.get("save_steps", general_params.get("print_step", 100))
    save_energy = general_params.get("save_energy", general_params.get("energy_steps", 100))
    
    traj_file = str(output_params.get("trajectory_file", output_params.get("traj_file", "trajectory.xyz")))
    traj_paths = []
    write_traj = traj_file.lower() != "none"
    if write_traj:
        assert traj_file.endswith(".xyz"), "Only .xyz output format is supported currently."
        from .utils import write_xyz_frame
        if batch_size ==1:
            traj_paths = [traj_file]
            ftraj = [open(traj_paths[0], "w")]
        else:
            num=len(str(batch_size-1))
            traj_paths = [traj_file.replace(".xyz", f'.{i:0{num}}.xyz') for i in range(batch_size)]
            ftraj = [open(p, "w") for p in traj_paths]

    def _indexed_paths(base_path, n):
        """Return n unique per-trajectory paths by injecting _i before extension.

        Uses os.path.splitext so naming works even when ".out" is missing or appears
        in the middle of the filename.
        Examples:
          - energies.out -> energies_0.out, energies_1.out
          - energies     -> energies_0, energies_1
          - my.out.file  -> my.out_0.file, my.out_1.file

        Parameters
        ----------
        base_path : str or os.PathLike
            Configured output filename.
        n : int
            Number of trajectory-specific paths to generate.

        Returns
        -------
        list of str
            Paths with zero-based trajectory indices inserted before the
            extension.
        """
        root, ext = os.path.splitext(base_path)
        return [f"{root}_{i}{ext}" for i in range(n)]

    # Get energy output file(s)
    # For batch_size > 1 and a single configured filename, generate per-trajectory
    # unique files by injecting _i before the extension via splitext.
    energy_file = output_params.get("energies_file", output_params.get("energy_output_file", None))
    energy_files = []
    if energy_file:
        if isinstance(energy_file, str):
            if batch_size == 1:
                energy_files = [energy_file]
            else:
                energy_files = _indexed_paths(energy_file, batch_size)
        elif isinstance(energy_file, (list, tuple)):
            # Explicit per-trajectory files provided by user.
            energy_files = list(energy_file)
        else:
            raise TypeError(
                "output_details.energies_file must be either a string or a list/tuple of strings"
            )

        # Validate list length early to avoid runtime IndexError in md.write_energy_output
        # (which indexes output_file[b] for b in range(batch_size)).
        if len(energy_files) != batch_size:
            raise ValueError(
                f"output_details.energies_file defines {len(energy_files)} file(s) "
                f"but batch_size is {batch_size}. Provide exactly one energy file per trajectory."
            )
            

    # Summary file setup: one summary file per trajectory in batch mode.
    # Uses the same splitext-safe indexing logic as energy files.
    summary_cfg = output_params.get("summary_file", None)
    summary_files = None
    if summary_cfg:
        if isinstance(summary_cfg, str):
            if batch_size == 1:
                # Single trajectory: use the configured summary filename as-is
                summary_files = [summary_cfg]
            else:
                # Multiple trajectories: append _i suffix to create separate summary per trajectory
                summary_files = _indexed_paths(summary_cfg, batch_size)
        elif isinstance(summary_cfg, (list, tuple)):
            # User provided explicit list of summary filenames (one per trajectory)
            summary_files = list(summary_cfg)
        else:
            raise TypeError(
                "output_details.summary_file must be either a string or a list/tuple of strings"
            )

        # Validate list length early to avoid downstream indexing mismatches.
        if len(summary_files) != batch_size:
            raise ValueError(
                f"output_details.summary_file defines {len(summary_files)} file(s) "
                f"but batch_size is {batch_size}. Provide exactly one summary file per trajectory."
            )

    # Track variance option
    track_variance = bool(output_params.get("track_variance", False))

    @jax.jit
    def mean_energies_and_remove_com(coordinates, velocities,epots):
        com = jnp.mean(coordinates[:,1:,:], axis=1, keepdims=True)
        coordinates = coordinates - com  # center at COM
        ekin = 0.5 * jnp.sum(
            masses[None,:] * jnp.sum(velocities**2, axis=-1)
        ) / batch_size  # kcal/mol
        epot = jnp.mean(epots)
        return coordinates, ekin+epot, epot, ekin
        

    time_start = time.time()
    time0 = time_start
    
    # Determine time format precision based on dt
    if dt_fs >= 1.0:
        time_decimals = 0
    else:
        time_decimals = len(str(dt_fs).split('.')[-1].rstrip('0'))
    
    # Get save_summary parameter
    save_summary = general_params.get("save_summary", None)
    if save_summary is not None and save_summary < save_energy:
        raise ValueError(f"save_summary ({save_summary}) must be >= save_energy ({save_energy})")
    
    # Get thermostat parameters
    thermostat_params = simulation_parameters.get("thermostat_parameters", simulation_parameters)
    if "NO_thermostat" in thermostat_params:
        is_nve = thermostat_params.get("NO_thermostat", True)
    else:
        # Backward compatibility with old name
        is_nve = thermostat_params.get("NVE_thermostat", True)  # Default to NVE
    
    # Prepare summary file(s) if save_summary parameter is set (interval between summary writes in steps)
    # If save_summary is None, summary output is disabled
    if save_summary is None:
        # No summary requested; disable summary output entirely
        summary_files = None
    elif summary_files is None:
        # Fallback: if save_summary is set but no summary_file config provided, create defaults
        if batch_size == 1:
            summary_files = ["summary.out"]
        else:
            # Default naming for per-trajectory summaries when batch_size > 1
            summary_files = [f"summary_{i}.out" for i in range(batch_size)]
    
    # Energy tracking for summary and drift calculation
    # These are initialized per-trajectory for batch mode (arrays with shape batch_size)
    initial_total_energy = None  # Baseline total energy per trajectory (set on first energy_data arrival)
    max_energy_drift = None      # Max energy deviation from baseline per trajectory (1D array in batch mode)
    energy_history = []          # Accumulate energy frames from integrator for summary statistics (cleared every save_summary steps)
    
    header = f"#{'Step':>10} {'Time[fs]':>12} {'Etot':>12} {'Epot':>12} {'Ekin':>12} {'ns/day':>12}"
    if batch_size == 1:
        print(header)

    for istep in range(start_step, n_steps):
        coordinates, velocities, accelerations, energies, energy_data, charges, frame_variance = integrate(
            coordinates, velocities, accelerations,
            step=istep,
            energy_output_file=energy_files if energy_file else None,
            energy_steps=save_energy
        )
        #print(f"DEBUG: charges={charges}, charges.shape={charges.shape if charges is not None else None}, coordinates.shape={coordinates.shape}, accelerations.shape={accelerations.shape}")
        # Collect energy data for summary statistics
        if energy_data is not None:
            energy_history.append(energy_data)
            # Set initial energies for drift calculation (per-trajectory)
            current_total = np.atleast_1d(np.asarray(energy_data['total_energies'], dtype=float))
            if initial_total_energy is None:
                initial_total_energy = current_total.copy()
                max_energy_drift = np.zeros_like(current_total, dtype=float)
            # Track maximum energy drift per trajectory
            drift = np.abs(current_total - initial_total_energy)
            max_energy_drift = np.maximum(max_energy_drift, drift)

        if (istep + 1) % save_steps == 0:
            time_elapsed = time.time() - time0
            time0 = time.time()
            time_per_step = time_elapsed / save_steps
            step_per_day = 60*60*24 / time_per_step
            ns_per_step = dt*us.NS
            ns_per_day = ns_per_step * step_per_day

            coordinates, total_energy, potential_energy, ekin = mean_energies_and_remove_com(
                coordinates, velocities,energies
            )

            # Format time in femtoseconds with appropriate precision
            time_fs = (istep+1)*dt * 1000.0  # Convert ps to fs
            if time_decimals == 0:
                time_str = f"{time_fs:.0f}"
            else:
                time_str = f"{time_fs:.{time_decimals}f}"

            line = f" {istep+1:10} {time_str:>12} {total_energy:12.3f} {potential_energy:12.3f} {ekin:12.3f} {ns_per_day:12.1f}"
            if batch_size == 1:
                print(line)

            if write_traj:
                coords = np.array(coordinates)
                for i in range(batch_size):
                    write_xyz_frame(
                        ftraj[i],
                        element_symbols,
                        coords[i],
                        charges[i] if 'charges' in system else None,
                        comment=f"Step {istep+1} E_pot={potential_energy:.6f}",
                    )
        
        # Write summary output if requested (every save_summary steps)
        # Summary aggregates energy statistics for each trajectory independently over the interval
        if save_summary is not None and summary_files is not None and (istep + 1) % save_summary == 0:
            from fennol.utils.io import human_time_duration
            
            # Calculate per-trajectory statistics over the summary interval (accumulated in energy_history)
            n_summary_steps = len(energy_history)
            if n_summary_steps > 0:
                # Helper function: extract per-trajectory value from energy dict
                # Handles case where energy data is stored as batch array (batch_size,) or per-traj
                def _extract_traj_val(entry, key, b):
                    arr = np.atleast_1d(np.asarray(entry[key], dtype=float))
                    # Index b selects the b-th trajectory; fallback to last if out of bounds
                    idx = b if b < arr.size else arr.size - 1
                    return arr[idx]
                
                # Time statistics
                time_for_interval = time.time() - time0
                simulated_time_ps = (istep + 1) * dt
                total_simulated_time_ps = simulated_time_ps * batch_size
                total_elapsed_time = time.time() - time_start
                
                # Average calculation speed
                avg_ns_per_day = ns_per_day  # Use the last calculated value
                avg_step_per_s = save_summary / time_for_interval
                
                # Estimate remaining time
                remaining_steps = n_steps - (istep + 1)
                est_remaining_time = remaining_steps * (total_elapsed_time / (istep + 1))
                est_total_duration = total_elapsed_time + est_remaining_time
                
                # Write summary for each trajectory independently (per-trajectory stats to per-trajectory file)
                for b in range(batch_size):
                    if b >= len(summary_files):
                        continue

                    # Extract trajectory b's energy series from accumulated history (all frames since last summary)
                    all_etot = np.array([_extract_traj_val(e, 'total_energies', b) for e in energy_history], dtype=float)
                    all_epot = np.array([_extract_traj_val(e, 'potential_energies', b) for e in energy_history], dtype=float)
                    all_ekin = np.array([_extract_traj_val(e, 'kinetic_energies', b) for e in energy_history], dtype=float)
                    all_temp = np.array([_extract_traj_val(e, 'temperatures', b) for e in energy_history], dtype=float)

                    # Calculate mean and standard deviation for trajectory b over the summary interval
                    avg_etot = np.mean(all_etot)
                    std_etot = np.std(all_etot)
                    avg_epot = np.mean(all_epot)
                    std_epot = np.std(all_epot)
                    avg_ekin = np.mean(all_ekin)
                    std_ekin = np.std(all_ekin)
                    avg_temp = np.mean(all_temp)
                    std_temp = np.std(all_temp)

                    # Compute energy drift percentage for trajectory b (NVE energy conservation quality metric)
                    drift_percent = 0.0
                    if initial_total_energy is not None and b < len(initial_total_energy) and initial_total_energy[b] != 0:
                        drift_percent = (max_energy_drift[b] / abs(initial_total_energy[b])) * 100.0

                    # Write trajectory-specific summary to its dedicated summary file
                    with open(summary_files[b], 'a') as f:
                        f.write("##################################################\n")
                        f.write(f"# Step {istep+1:_} of {n_steps:_}  ({((istep+1)/n_steps*100):.3f} %)\n")
                        f.write(f"# Simulated time      : {simulated_time_ps:.3f} ps\n")
                        f.write(f"# Tot. Simu. time     : {total_simulated_time_ps:.3f} ps\n")
                        f.write(f"# Tot. elapsed time   : {human_time_duration(total_elapsed_time)}\n")
                        f.write(f"# Avg. calc. speed: {avg_ns_per_day:.2f} ns/day  ( {avg_step_per_s:.2f} step/s )\n")
                        f.write(f"# Est. total duration   : {human_time_duration(est_total_duration)}\n")
                        f.write(f"# Est. remaining time : {human_time_duration(est_remaining_time)}\n")
                        f.write(f"# Time for {save_summary:_} steps : {human_time_duration(time_for_interval)}\n")
                        # Only show energy drift for NVE simulations
                        if is_nve:
                            f.write(f"# Maximum energy drift (NVE): {max_energy_drift[b]:.2f} kcal/mol ({drift_percent:.1f}%)\n")
                        f.write(f"# Averages over last {n_summary_steps * save_energy:_} steps :\n")
                        f.write(f"#   Etot       : {avg_etot:11.2f}   +/- {std_etot:9.3f}  kcal/mol\n")
                        f.write(f"#   Epot       : {avg_epot:11.2f}   +/- {std_epot:9.2f}  kcal/mol\n")
                        f.write(f"#   Ekin       : {avg_ekin:11.3f}   +/- {std_ekin:9.2f}  kcal/mol\n")
                        f.write(f"#   Temper     : {avg_temp:11.1f}   +/- {std_temp:9.0f}  Kelvin\n")
                        f.write("##################################################\n\n")
                
                # Clear energy history for next interval
                energy_history.clear()


    if write_traj:
        for f in ftraj: 
            f.close()
    # --- Always save last state for restart ---
    # Ensure directory exists (should, as it's input yaml dir)
    try:
        os.makedirs(os.path.dirname(restart_file), exist_ok=True)
    except Exception:
        pass
    # Convert JAX arrays to numpy before saving to ensure compatibility
    try:
        save_coords = np.asarray(coordinates)
        save_vels = np.asarray(velocities)
        save_accs = np.asarray(accelerations)
    except Exception:
        save_coords = coordinates
        save_vels = velocities
        save_accs = accelerations

    # Ensure we know the exact filename np.savez will create
    restart_save_file = restart_file if restart_file.endswith(".npz") else restart_file + ".npz"
    if batch_size > 1 and os.path.exists(restart_save_file):
        archived = _next_indexed_path(restart_save_file)
        # _next_indexed_path only moves the plain file in the "no indexed variants" case.
        if os.path.exists(restart_save_file):
            shutil.move(restart_save_file, archived)
    np.savez(restart_save_file,
        coordinates=save_coords,
        velocities=save_vels,
        accelerations=save_accs,
        step=n_steps
    )
    _vprint(f"# Saved last state to {restart_save_file}")
    from fennol.utils.io import human_time_duration
    total_time = time.time() - time_start
    nsperday = (simulation_time / total_time)*60*60*24*us.NS
    print(f"# {simulation_time*us.PS} ps simulation completed in {human_time_duration(total_time)} ({nsperday:.1f} ns/day)")

    # ================================================================ #
    # Batch artifact export: move per-trajectory outputs into SIMXXXXX dirs
    # ================================================================ #
    # This section organizes batch run outputs into timestamped simulation folders (SIM00000, SIM00001, ...)
    # Each SIM folder contains a single trajectory's outputs (trajectory.xyz, energies.out, summary.out)
    # plus copies of the input configuration (input.yaml, starting geometry)
    # This structure enables easy tracking and comparison of multiple parallel simulations
    
    #print(f"# [BATCH_DEBUG] Entering batch artifact export phase (batch_size={batch_size})")
    if batch_size <= 1:
        #print("# [BATCH_DEBUG] batch_size <= 1, skipping SIM export logic")
        return

    def _resolve_existing_path(path_str, bases):
        """Resolve a path against absolute, candidate-base, and current paths.

        Parameters
        ----------
        path_str : str or os.PathLike or None
            Path to resolve.
        bases : sequence of str or os.PathLike
            Directories searched for a relative path, in priority order.

        Returns
        -------
        str, os.PathLike, or None
            Existing path, made absolute for the current-directory fallback;
            otherwise ``None``.
        """
        if path_str is None:
            return None
        if os.path.isabs(path_str) and os.path.exists(path_str):
            return path_str
        for b in bases:
            cand = os.path.join(b, path_str)
            if os.path.exists(cand):
                return cand
        if os.path.exists(path_str):
            return os.path.abspath(path_str)
        return None

    def _move_if_exists(src_path, dst_dir, dst_name=None):
        """Move an existing file into a directory, optionally renaming it.

        Parameters
        ----------
        src_path : str or os.PathLike or None
            Source file. ``None`` is skipped silently; a missing non-None
            source is reported.
        dst_dir : str or os.PathLike
            Destination directory, which must already exist.
        dst_name : str, optional
            Destination filename. Defaults to the source basename.

        Returns
        -------
        None
            Moves the source file when it exists, replacing an existing target.
        """
        if src_path is None:
            #print(f"# [BATCH_DEBUG] move skipped (source is None) -> dst_dir={dst_dir}")
            return
        if os.path.isfile(src_path):
            target_name = dst_name if dst_name else os.path.basename(src_path)
            target_path = os.path.join(dst_dir, target_name)
            # Remove target if exists to avoid shutil.move conflicts
            if os.path.exists(target_path):
                os.remove(target_path)
            shutil.move(src_path, target_path)
            #print(f"# [BATCH_DEBUG] moved '{src_path}' -> '{target_path}'")
        else:
            print(f"# Warning: expected file not found, skipping move: {src_path}")

    def _copy_if_exists(src_path, dst_dir, dst_name=None):
        """Copy an existing file into a directory, optionally renaming it.

        Parameters
        ----------
        src_path : str or os.PathLike or None
            Source file. ``None`` is skipped silently; a missing non-None
            source is reported.
        dst_dir : str or os.PathLike
            Destination directory, which must already exist.
        dst_name : str, optional
            Destination filename. Defaults to the source basename.

        Returns
        -------
        None
            Copies the source file when it exists.
        """
        if src_path is None:
            #print(f"# [BATCH_DEBUG] copy skipped (source is None) -> dst_dir={dst_dir}")
            return
        if os.path.isfile(src_path):
            target_name = dst_name if dst_name else os.path.basename(src_path)
            target_path = os.path.join(dst_dir, target_name)
            shutil.copy2(src_path, target_path)
            #print(f"# [BATCH_DEBUG] copied '{src_path}' -> '{target_path}'")
        else:
            print(f"# Warning: expected file not found, skipping copy: {src_path}")

    def _copy_input_yaml_with_seed(src_path, dst_dir, seed_value):
        """Copy a run's YAML into a SIM directory for a single-trajectory rerun.

        The first ``seed`` entry is replaced (or appended if absent), and the
        first ``batch_size`` entry, if present, is set to one.

        Parameters
        ----------
        src_path : str or os.PathLike or None
            Source YAML file.
        dst_dir : str or os.PathLike
            Destination directory.
        seed_value : int
            Seed assigned to this trajectory.

        Returns
        -------
        None
            Writes the copied and updated YAML when the source exists. Missing
            files and copy/update failures are reported to standard output.
        """
        if src_path is None:
            return
        if not os.path.isfile(src_path):
            print(f"# Warning: expected input YAML not found, skipping copy: {src_path}")
            return

        dst_path = os.path.join(dst_dir, os.path.basename(src_path))
        try:
            with open(src_path, "r", encoding="utf-8") as f:
                content = f.read()

            # Replace first non-comment seed line while preserving indentation.
            seed_pattern = re.compile(r"^(\s*)seed\s*:\s*.*$", re.MULTILINE)
            if seed_pattern.search(content):
                content = seed_pattern.sub(rf"\1seed: {int(seed_value)}", content, count=1)
            else:
                # Fallback if seed key is missing: append a seed entry at end.
                content = content.rstrip() + f"\nseed: {int(seed_value)}\n"

            # Ensure SIM input YAML is configured for single-trajectory reruns.
            # Set the first batch_size entry to 1 (preserving indentation).
            batch_pattern = re.compile(r"^(\s*)batch_size\s*:\s*.*$", re.MULTILINE)
            if batch_pattern.search(content):
                content = batch_pattern.sub(r"\1batch_size: 1", content, count=1)

            with open(dst_path, "w", encoding="utf-8") as f:
                f.write(content)
        except Exception as exc:
            print(f"# Warning: failed to copy/update input YAML '{src_path}' -> '{dst_path}': {exc}")

    # Scan existing SIMXXXXX folders and allocate new sequential indices
    sim_root = os.getcwd()
    #print(f"# [BATCH_DEBUG] scanning existing SIM dirs in: {sim_root}")
    existing = []
    for name in os.listdir(sim_root):
        m = re.fullmatch(r"SIM(\d{5})", name)
        if m and os.path.isdir(os.path.join(sim_root, name)):
            existing.append(int(m.group(1)))
    # Allocate next batch: if folders exist, start after the highest; else start at 0
    start_sim = (max(existing) + 1) if existing else 0
    if existing:
        #print(f"# [BATCH_DEBUG] existing SIM indices: {sorted(existing)}")
        pass
    else:
        #print("# [BATCH_DEBUG] no existing SIM dirs found; starting at SIM00000")
        pass
    #print(f"# [BATCH_DEBUG] allocated start index: {start_sim:05d}")

    # Create SIM folders for this batch (batch_size of them)
    sim_dirs = []
    for i in range(batch_size):
        dname = f"SIM{start_sim + i:05d}"
        dpath = os.path.join(sim_root, dname)
        os.makedirs(dpath, exist_ok=True)
        sim_dirs.append(dpath)
    #print(f"# [BATCH_DEBUG] created/verified SIM dirs: {[os.path.basename(d) for d in sim_dirs]}")

    # Resolve paths to input files (initial geometry, input YAML) for copying
    input_file_abs = os.path.abspath(args.input_file)
    #print(f"# [BATCH_DEBUG] input file resolved to: {input_file_abs}")
    initial_geom_abs = None
    if isinstance(initial_xyz, str):
        # Try to resolve initial geometry file in input dir or current dir
        initial_geom_abs = _resolve_existing_path(
            initial_xyz,
            [input_yaml_dir, os.getcwd()]
        )
    #print(f"# [BATCH_DEBUG] initial geometry resolved to: {initial_geom_abs}")

    # Prepare per-trajectory summary file sources (per-trajectory summary files from main run)
    per_summary_sources = None
    if isinstance(summary_files, list):
        # summary_files contains the actual per-trajectory summary output files
        per_summary_sources = summary_files
    #print(f"# [BATCH_DEBUG] per_summary_sources: {per_summary_sources}")

    # Destination base names: files copied into SIM folders are renamed to configured base names (no _i suffix)
    # This makes each SIM folder independent and self-contained
    traj_dst_name = os.path.basename(traj_file) if write_traj else None
    if isinstance(energy_file, str):
        energy_dst_name = os.path.basename(energy_file)
    else:
        energy_dst_name = None
    if isinstance(summary_cfg, str):
        summary_dst_name = os.path.basename(summary_cfg)
    else:
        summary_dst_name = None
    _vprint(
    #    f"# [BATCH_DEBUG] destination base names -> "
        f"# traj: {traj_dst_name}, energy: {energy_dst_name}, summary: {summary_dst_name}"
    )

    # Move/copy per-trajectory outputs into their respective SIM folders
    for i, sim_dir in enumerate(sim_dirs):
        #print(f"# [BATCH_DEBUG] processing trajectory index {i} for '{sim_dir}'")
        
        # Move trajectory file (generated output with _i suffix) -> destination with base name
        if write_traj and i < len(traj_paths):
            _move_if_exists(os.path.abspath(traj_paths[i]), sim_dir, traj_dst_name)

        # Move energy file (generated output with _i suffix) -> destination with base name
        if energy_file and i < len(energy_files):
            if energy_dst_name:
                _move_if_exists(os.path.abspath(energy_files[i]), sim_dir, energy_dst_name)
            else:
                # If energy_file is a custom list, keep source basename
                _move_if_exists(os.path.abspath(energy_files[i]), sim_dir)

        # Move summary file (per-trajectory summary from main run) -> destination with base name
        if per_summary_sources is not None and i < len(per_summary_sources):
            if summary_dst_name:
                _move_if_exists(os.path.abspath(per_summary_sources[i]), sim_dir, summary_dst_name)
            else:
                _move_if_exists(os.path.abspath(per_summary_sources[i]), sim_dir)

        # Always copy input YAML and starting geometry.
        # For input YAML, rewrite seed to the trajectory-specific seed.
        _copy_input_yaml_with_seed(input_file_abs, sim_dir, trajectory_seeds[i])
        _copy_if_exists(initial_geom_abs, sim_dir)

        # Save per-trajectory initial state for reproducibility.
        per_init_file = os.path.join(sim_dir, f"{init_prefix}.dyn.init.npz")
        np.savez(
            per_init_file,
            coordinates=np.asarray(init_coords[i]),
            velocities=np.asarray(init_vels[i]),
            accelerations=np.asarray(init_accs[i]),
        )

    # Report completion of batch artifact export
    if batch_size > 1:
        _vprint(
            f"# Exported batch artifacts into {batch_size} simulation folder(s): "
            f"SIM{start_sim:05d}..SIM{start_sim + batch_size - 1:05d}"
        )
        #print("# [BATCH_DEBUG] batch artifact export phase completed")

if __name__ == "__main__":
    main()
