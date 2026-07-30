import json
import re
import shutil
from pathlib import Path
from typing import List

from dflow.python import Artifact, BigParameter, OP, OPIO, OPIOSign

from dptbflow.utils.fs import pack_paths, set_directory, unpack_archive
from dptbflow.utils.logging import print_banner, probe_versions, run_command, write_json_log


_STRUCTURE_SUFFIXES = {".vasp", ".poscar", ".cif", ".pdb", ".xyz"}


def _structure_files(paths):
    structures = []
    for path in paths:
        path = Path(path)
        if not path.is_file():
            continue
        if path.suffix.lower() in _STRUCTURE_SUFFIXES or path.name.upper().startswith(("POSCAR", "STRU")):
            structures.append(path)
    return structures


def _safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def _write_get_s_input(path: Path, config: dict, ntypes: int):
    params = {
        "ntype": ntypes,
        "calculation": "get_S",
        "basis_type": "lcao",
        **(config.get("input_params") or {}),
    }
    if str(params.get("calculation", "")).lower() != "get_s":
        raise ValueError("postprocess.overlap.input_params.calculation must be get_S")
    lines = ["INPUT_PARAMETERS"]
    lines.extend(f"{key} {value}" for key, value in params.items())
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _validate_get_s_input(path: Path):
    calculation = None
    for line in path.read_text(encoding="utf-8").splitlines():
        content = line.split("#", 1)[0].strip()
        fields = content.split()
        if len(fields) >= 2 and fields[0].lower() == "calculation":
            calculation = fields[1]
            break
    if calculation is None or calculation.lower() != "get_s":
        raise ValueError(f"ABACUS overlap INPUT must set 'calculation get_S': {path}")


def _prepare_get_s_input(source: Path, task_dir: Path, config: dict, ntypes: int):
    input_path = task_dir / "INPUT"
    if source:
        shutil.copy2(source, input_path)
    else:
        _write_get_s_input(input_path, config, ntypes)
    _validate_get_s_input(input_path)
    return input_path


def _write_kpt(path: Path, config: dict):
    grid = list(config.get("kpt_grid") or [1, 1, 1])
    shift = list(config.get("kpt_shift") or [0, 0, 0])
    if len(grid) != 3 or any(int(value) <= 0 for value in grid):
        raise ValueError("postprocess.overlap.kpt_grid must contain three positive integers")
    if len(shift) != 3:
        raise ValueError("postprocess.overlap.kpt_shift must contain three values")
    mode = str(config.get("kpt_mode", "Gamma"))
    path.write_text(
        "K_POINTS\n0\n"
        f"{mode}\n"
        + " ".join(str(int(value)) for value in grid)
        + " "
        + " ".join(str(value) for value in shift)
        + "\n",
        encoding="utf-8",
    )


def _split_pp_orb_files(aux_files: List[Path]):
    pp_files = [Path(path).name for path in aux_files if Path(path).suffix.lower() != ".orb"]
    orb_files = [Path(path).name for path in aux_files if Path(path).suffix.lower() == ".orb"]
    return pp_files, orb_files


def _prepare_stru(structure: Path, task_dir: Path, aux_files: List[Path], config: dict):
    import dpdata
    from dpgen.generator.lib.abacus_scf import make_abacus_scf_stru

    type_map = list(config.get("type_map") or [])
    pp_files, orb_files = _split_pp_orb_files(aux_files)
    if not type_map:
        raise ValueError("inputs.type_map is required for ABACUS get_S")
    if not pp_files:
        raise ValueError("inputs.pp_orb_paths must contain pseudopotential files for ABACUS get_S")
    if len(pp_files) != len(type_map):
        raise ValueError(
            f"expected one pseudopotential per inputs.type_map entry: {type_map}, got {pp_files}"
        )
    if len(orb_files) != len(type_map):
        raise ValueError(
            f"expected one orbital per inputs.type_map entry: {type_map}, got {orb_files}"
        )

    system = dpdata.System(
        str(structure),
        fmt=config.get("structure_format", "vasp/poscar"),
        type_map=type_map or None,
    )
    text = make_abacus_scf_stru(
        system.data,
        fp_pp_files=pp_files,
        fp_orb_files=orb_files,
        type_map=type_map or None,
        pporb=".",
    )
    (task_dir / "STRU").write_text(text, encoding="utf-8")
    from ase.io import write

    write(task_dir / "STRU.cif", system.to_ase_structure()[0], format="cif")
    return len(system.data["atom_names"])


def _find_abacus_output(task_dir: Path):
    default = task_dir / "OUT.ABACUS"
    if default.is_dir():
        return default
    candidates = sorted(path for path in task_dir.glob("OUT.*") if path.is_dir())
    if len(candidates) != 1:
        raise RuntimeError(f"expected one ABACUS output directory in {task_dir}, found {candidates}")
    return candidates[0]


def _abacus_failure_detail(task_dir: Path, stdout: str, stderr: str):
    sections = []
    if stdout and stdout.strip():
        sections.append(f"stdout:\n{stdout.strip()}")
    if stderr and stderr.strip():
        sections.append(f"stderr:\n{stderr.strip()}")
    log_paths = sorted(task_dir.glob("OUT.*/running*.log")) + sorted(task_dir.glob("OUT.*/warning.log"))
    for path in log_paths:
        content = path.read_text(encoding="utf-8", errors="replace").strip()
        if content:
            sections.append(f"{path.relative_to(task_dir)}:\n{content[-20000:]}")
    return "\n\n".join(sections) or "ABACUS produced no diagnostic output"


class RunAbacusOverlap(OP):
    @classmethod
    def get_input_sign(cls):
        return OPIOSign(
            {
                "relaxed_systems": Artifact(Path),
                "overlap_config": BigParameter(dict),
                "overlap_input": Artifact(Path, optional=True),
                "pp_orb": Artifact(List[Path], optional=True),
            }
        )

    @classmethod
    def get_output_sign(cls):
        return OPIOSign(
            {
                "abacus_overlap_data": Artifact(Path),
                "log": Artifact(Path),
                "summary": BigParameter(dict),
            }
        )

    @OP.exec_sign_check
    def execute(self, op_in: OPIO) -> OPIO:
        print_banner("dptbflow postprocess step 2: ABACUS get_S")
        config = op_in["overlap_config"]
        work_dir = Path("post_overlap_abacus")
        raw_dir = work_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        versions = probe_versions(config.get("version_commands"), work_dir / "software_versions.log")
        structures = _structure_files(unpack_archive(op_in["relaxed_systems"], work_dir / "structures"))
        if not structures:
            raise ValueError("no supported relaxed structure files found for ABACUS get_S")

        aux_files = [Path(path).absolute() for path in (op_in.get("pp_orb") or [])]
        input_file = Path(op_in["overlap_input"]).absolute() if op_in.get("overlap_input") else None
        command = config.get("command", "abacus")
        manifest = []
        task_dirs = []
        for idx, structure in enumerate(structures):
            task_name = f"overlap_{idx:04d}_{_safe_name(structure.stem)}"
            task_dir = raw_dir / task_name
            task_dir.mkdir(parents=True, exist_ok=True)
            for source in aux_files:
                shutil.copy2(source, task_dir / source.name)
            ntypes = _prepare_stru(structure, task_dir, aux_files, config)
            _prepare_get_s_input(input_file, task_dir, config, ntypes)
            _write_kpt(task_dir / "KPT", config)

            with set_directory(task_dir):
                ret, out, err = run_command(command, shell=True)
                Path("stdout.log").write_text(out or "", encoding="utf-8")
                Path("stderr.log").write_text(err or "", encoding="utf-8")
            if ret != 0:
                detail = _abacus_failure_detail(task_dir, out, err)
                raise RuntimeError(f"ABACUS get_S failed in {task_name}: {command}\n{detail}")
            output_dir = _find_abacus_output(task_dir)
            if not (output_dir / "INPUT").exists():
                shutil.copy2(task_dir / "INPUT", output_dir / "INPUT")
            if not (output_dir / "STRU.cif").exists():
                shutil.copy2(task_dir / "STRU.cif", output_dir / "STRU.cif")
            required = [output_dir / "SR.csr", output_dir / "running_get_S.log", output_dir / "STRU.cif", output_dir / "INPUT"]
            missing = [str(path) for path in required if not path.exists()]
            if missing:
                raise RuntimeError(f"ABACUS get_S output is incomplete for {structure.name}: {missing}")
            manifest.append(
                {
                    "index": idx,
                    "source_name": structure.name,
                    "source_stem": structure.stem,
                    "task_dir": task_name,
                }
            )
            task_dirs.append(task_dir)

        manifest_path = work_dir / "overlap_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        archive = pack_paths([*task_dirs, manifest_path], "abacus_overlap_data.tar.gz", work_dir)
        summary = {"step": "postprocess_abacus_get_s", "n_structures": len(structures), "versions": versions}
        write_json_log(work_dir / "summary.json", summary)
        return OPIO({"abacus_overlap_data": archive, "log": (work_dir / "summary.json").absolute(), "summary": summary})


class ConvertAbacusOverlap(OP):
    @classmethod
    def get_input_sign(cls):
        return OPIOSign(
            {
                "abacus_overlap_data": Artifact(Path),
                "overlap_config": BigParameter(dict),
            }
        )

    @classmethod
    def get_output_sign(cls):
        return OPIOSign(
            {
                "overlaps": Artifact(Path),
                "log": Artifact(Path),
                "summary": BigParameter(dict),
            }
        )

    @OP.exec_sign_check
    def execute(self, op_in: OPIO) -> OPIO:
        print_banner("dptbflow postprocess step 3: dftio get_S conversion")
        config = op_in["overlap_config"]
        work_dir = Path("post_overlap_dftio")
        raw_dir = work_dir / "raw"
        output_dir = work_dir / "overlaps"
        output_dir.mkdir(parents=True, exist_ok=True)
        versions = probe_versions(config.get("dftio_version_commands"), work_dir / "software_versions.log")
        unpack_archive(op_in["abacus_overlap_data"], raw_dir)
        manifest_path = raw_dir / "overlap_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        from dftio.io.parse import ParserRegister

        converted_manifest = []
        for item in manifest:
            task_name = item["task_dir"]
            converted_dir = work_dir / "converted" / task_name
            args = {
                "command": "parse",
                "log_level": 20,
                "log_path": None,
                "mode": "abacus",
                "num_workers": 1,
                "root": str(raw_dir),
                "prefix": task_name,
                "outroot": str(converted_dir),
                "format": "dat",
                "hamiltonian": False,
                "overlap": True,
                "density_matrix": False,
                "eigenvalue": False,
                "band_index_min": 0,
                "energy": False,
            }
            parser = ParserRegister(**args)
            if len(parser) != 1:
                raise RuntimeError(f"dftio expected one get_S calculation for {task_name}, found {len(parser)}")
            parser.write(idx=0, **args)
            candidates = list(converted_dir.rglob("overlaps.h5"))
            if len(candidates) != 1:
                raise RuntimeError(f"dftio did not produce one overlaps.h5 for {task_name}: {candidates}")
            overlap_dir = output_dir / task_name
            overlap_dir.mkdir(parents=True, exist_ok=True)
            overlap_path = overlap_dir / "overlaps.h5"
            shutil.copy2(candidates[0], overlap_path)
            converted_manifest.append({**item, "overlap_path": str(Path("overlaps") / task_name / "overlaps.h5")})

        output_manifest = work_dir / "overlap_manifest.json"
        output_manifest.write_text(json.dumps(converted_manifest, indent=2), encoding="utf-8")
        archive = pack_paths([output_dir, output_manifest], "overlaps.tar.gz", work_dir)
        summary = {"step": "postprocess_dftio_get_s", "n_overlaps": len(converted_manifest), "versions": versions}
        write_json_log(work_dir / "summary.json", summary)
        return OPIO({"overlaps": archive, "log": (work_dir / "summary.json").absolute(), "summary": summary})
