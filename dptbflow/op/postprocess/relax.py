from pathlib import Path
import json
import shutil
from typing import List

from dflow.python import Artifact, BigParameter, OP, OPIO, OPIOSign

from dptbflow.utils.dispatcher import run_dispatcher_tasks
from dptbflow.utils.fs import collect_outputs, pack_paths, set_directory
from dptbflow.utils.logging import print_banner, probe_versions, run_command, write_json_log


class RelaxStructures(OP):
    @classmethod
    def get_input_sign(cls):
        return OPIOSign(
            {
                "init_confs": Artifact(List[Path]),
                "relax_config": BigParameter(dict),
                "dispatcher_config": BigParameter(dict),
                "deepmd_model": Artifact(Path, optional=True),
            }
        )

    @classmethod
    def get_output_sign(cls):
        return OPIOSign(
            {
                "relaxed_systems": Artifact(Path),
                "log": Artifact(Path),
                "summary": BigParameter(dict),
            }
        )

    @OP.exec_sign_check
    def execute(self, op_in: OPIO) -> OPIO:
        print_banner("dptbflow postprocess step 1: structure relaxation")
        init_confs = op_in["init_confs"]
        config = op_in["relax_config"]
        dispatcher_config = op_in["dispatcher_config"]
        work_dir = Path("post_relax")
        work_dir.mkdir(exist_ok=True)
        versions = probe_versions(config.get("version_commands"), work_dir / "software_versions.log")

        if config.get("type", "pass") == "pass":
            if dispatcher_config:
                print("[dptbflow] relax.type=pass, forwarding input structures through dpdispatcher.")
                task_dirs = []
                for idx, conf in enumerate(init_confs):
                    conf = Path(conf)
                    task_dir = work_dir / f"relax_pass_{idx:04d}_{conf.stem}"
                    task_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(conf, task_dir / "input.vasp")
                    task_dirs.append(task_dir)
                run_dispatcher_tasks(
                    dispatcher_config,
                    work_dir,
                    task_dirs,
                    "python -c \"import shutil; shutil.copyfile('input.vasp', 'relaxed.vasp')\"",
                    forward_files=["input.vasp"],
                    backward_files=["relaxed.vasp", "stdout.log", "stderr.log"],
                )
                outputs = [task_dir / "relaxed.vasp" for task_dir in task_dirs]
            else:
                print("[dptbflow] relax.type=pass, forwarding input structures.")
                outputs = [Path(path) for path in init_confs]
        else:
            outputs = []
            task_dirs = []
            for idx, conf in enumerate(init_confs):
                conf = Path(conf)
                task_name = f"relax_{idx:04d}_{conf.stem}"
                task_dir = work_dir / task_name
                task_dir.mkdir(parents=True, exist_ok=True)
                model_name = None
                if "deepmd_model" in op_in and op_in["deepmd_model"]:
                    model_name = Path(op_in["deepmd_model"]).name
                    shutil.copy2(op_in["deepmd_model"], task_dir / model_name)
                _prepare_relax_task(conf, task_dir, config, model_name)
                task_dirs.append(task_dir)

            command = _relax_command(config)
            if dispatcher_config:
                forward_files = ["input.vasp", "in.lammps", "lammps.data", "convert_relaxed.py"]
                if op_in.get("deepmd_model"):
                    forward_files.append(Path(op_in["deepmd_model"]).name)
                run_dispatcher_tasks(
                    dispatcher_config,
                    work_dir,
                    task_dirs,
                    command,
                    forward_files=forward_files,
                    backward_files=list(config.get("output_patterns") or []) + ["relaxed.data", "log.lammps", "stdout.log", "stderr.log"],
                )
            else:
                for task_dir in task_dirs:
                    with set_directory(task_dir):
                        ret, out, err = run_command(command, shell=True)
                        Path("stdout.log").write_text(out or "", encoding="utf-8")
                        Path("stderr.log").write_text(err or "", encoding="utf-8")
                        if ret != 0:
                            raise RuntimeError(f"Relax command failed in {task_dir.name}: {command}\n{err}")

            for task_dir in task_dirs:
                task_outputs = collect_outputs(config.get("output_patterns"), task_dir)
                outputs.extend(task_outputs)

        archive = pack_paths(outputs, "relaxed_systems.tar.gz", work_dir)
        summary = {
            "step": "postprocess_relax",
            "relax_type": config.get("type", "pass"),
            "n_inputs": len(init_confs),
            "n_outputs": len(outputs),
            "versions": versions,
        }
        write_json_log(work_dir / "summary.json", summary)
        return OPIO({"relaxed_systems": archive, "log": (work_dir / "summary.json").absolute(), "summary": summary})


def _prepare_relax_task(conf: Path, task_dir: Path, config: dict, model_name: str):
    relax_type = str(config.get("type", "pass")).lower()
    shutil.copy2(conf, task_dir / "input.vasp")
    if relax_type not in {"lammps", "deepmd", "dp", "deeppotential"}:
        command = config.get("command")
        if not command:
            raise ValueError("postprocess.relax.command is required unless relax.type is pass/lammps")
        return
    if not model_name:
        raise ValueError("inputs.deepmd_model_path or inputs.deepmd_model_uri is required for LAMMPS relaxation")

    from ase.data import atomic_masses, atomic_numbers
    from ase.io import read, write

    atoms = read(conf)
    specorder = config.get("type_map") or _build_specorder(atoms)
    write(task_dir / "lammps.data", atoms, format="lammps-data", specorder=specorder)
    fixed_ids = _fixed_atom_ids(atoms, config)
    lammps_input = _lammps_input(config, model_name, specorder, fixed_ids, atomic_numbers, atomic_masses)
    (task_dir / "in.lammps").write_text(lammps_input, encoding="utf-8")
    (task_dir / "convert_relaxed.py").write_text(_convert_relaxed_script(specorder), encoding="utf-8")


def _relax_command(config: dict) -> str:
    command = config.get("command")
    relax_type = str(config.get("type", "pass")).lower()
    if relax_type not in {"lammps", "deepmd", "dp", "deeppotential"}:
        if not command:
            raise ValueError("postprocess.relax.command is required unless relax.type is pass/lammps")
        return command
    command = command or "lmp"
    if "-i" not in command.split():
        command = f"{command} -i in.lammps -log log.lammps"
    return f"{command} && python convert_relaxed.py"


def _build_specorder(atoms):
    specorder = []
    for symbol in atoms.get_chemical_symbols():
        if symbol not in specorder:
            specorder.append(symbol)
    return specorder


def _fixed_atom_ids(atoms, config: dict):
    fixed_ids = config.get("fixed_atom_ids", [])
    if fixed_ids:
        return [int(idx) for idx in fixed_ids]
    fixed_indices = config.get("fixed_atom_indices", [])
    if fixed_indices:
        return [int(idx) + 1 for idx in fixed_indices]
    fixed_z_ranges = config.get("fixed_z_ranges", [])
    if not fixed_z_ranges:
        return []
    ids = []
    positions = atoms.get_positions()
    for idx, pos in enumerate(positions, start=1):
        z = float(pos[2])
        for z_min, z_max in fixed_z_ranges:
            if float(z_min) <= z <= float(z_max):
                ids.append(idx)
                break
    return ids


def _mass_lines(specorder, atomic_numbers, atomic_masses):
    lines = []
    for idx, symbol in enumerate(specorder, start=1):
        z = atomic_numbers[symbol]
        mass = float(atomic_masses[z])
        lines.append(f"mass {idx} {mass:.6f}  # {symbol}")
    return "\n".join(lines)


def _group_fixed_by_ids(fixed_ids):
    if not fixed_ids:
        return "# no fixed atoms"
    ids = " ".join(str(idx) for idx in sorted(set(fixed_ids)))
    return "\n".join(
        [
            f"group fixed id {ids}",
            "group mobile subtract all fixed",
            "fix freeze fixed spring/self 1e8",
        ]
    )


def _ensemble_block(config: dict, no_group: bool):
    ensemble = str(config.get("ensemble", "min")).lower()
    temp = float(config.get("temp", config.get("temperature", 300)))
    press = float(config.get("press", config.get("pressure", 0.0)))
    dt = float(config.get("dt", 0.001))
    nsteps = int(config.get("nsteps", 1000))
    group_name = "all" if no_group else "mobile"
    if ensemble == "min":
        return (
            "thermo          100\n"
            "min_style       cg\n"
            f"minimize        1e-6 1e-8 1000 {nsteps}\n"
            "write_data      relaxed.data"
        )
    if ensemble == "nvt":
        return (
            f"velocity        {group_name} create {temp:g} 12345 mom yes rot yes dist gaussian\n"
            f"fix             1 {group_name} nvt temp {temp:g} {temp:g} 0.1\n"
            "thermo          100\n"
            f"timestep        {dt:g}\n"
            f"run             {nsteps}\n"
            "write_data      relaxed.data"
        )
    if ensemble == "npt":
        return (
            f"velocity        {group_name} create {temp:g} 12345 mom yes rot yes dist gaussian\n"
            f"fix             1 {group_name} npt temp {temp:g} {temp:g} 0.1 iso {press:.6f} {press:.6f} 1.0 dilate {group_name}\n"
            "thermo          100\n"
            f"timestep        {dt:g}\n"
            f"run             {nsteps}\n"
            "write_data      relaxed.data"
        )
    if ensemble == "nve":
        return (
            f"velocity        {group_name} create {temp:g} 12345 mom yes rot yes dist gaussian\n"
            f"fix             1 {group_name} nve\n"
            "thermo          100\n"
            f"timestep        {dt:g}\n"
            f"run             {nsteps}\n"
            "write_data      relaxed.data"
        )
    raise ValueError("postprocess.relax.ensemble must be one of min/nvt/npt/nve")


def _lammps_input(config, model_name, specorder, fixed_ids, atomic_numbers, atomic_masses):
    group_lines = _group_fixed_by_ids(fixed_ids)
    pair_style = config.get("pair_style", f"deepmd {model_name}")
    pair_coeff = config.get("pair_coeff", f"* * {' '.join(specorder)}")
    return f"""# Auto-generated by dptbflow
units           metal
atom_style      atomic
boundary        p p p

read_data       lammps.data

{_mass_lines(specorder, atomic_numbers, atomic_masses)}

pair_style      {pair_style}
pair_coeff      {pair_coeff}

neighbor        2.0 bin
neigh_modify    every 10 delay 0 check yes

{group_lines}

{_ensemble_block(config, group_lines == "# no fixed atoms")}
"""


def _convert_relaxed_script(specorder):
    payload = json.dumps(specorder)
    return f"""from ase.data import atomic_numbers
from ase.io import read, write

specorder = {payload}
z_of_type = {{idx + 1: atomic_numbers[symbol] for idx, symbol in enumerate(specorder)}}
atoms = read("relaxed.data", format="lammps-data", Z_of_type=z_of_type)
write("relaxed.vasp", atoms, vasp5=True)
"""
