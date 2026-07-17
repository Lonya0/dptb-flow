from pathlib import Path
from typing import List

from dflow.python import Artifact, BigParameter, OP, OPIO, OPIOSign

from dptbflow.utils.dispatcher import run_dispatcher_tasks
from dptbflow.utils.fs import collect_outputs, pack_paths, safe_symlink, set_directory, to_deepmd_labeled_system
from dptbflow.utils.logging import print_banner, probe_versions, run_command, write_json_log


class RunAIMD(OP):
    @classmethod
    def get_input_sign(cls):
        return OPIOSign(
            {
                "init_confs": Artifact(List[Path]),
                "aimd_config": BigParameter(dict),
                "skip_aimd": BigParameter(bool),
                "dispatcher_config": BigParameter(dict),
                "pp_orb": Artifact(List[Path], optional=True),
            }
        )

    @classmethod
    def get_output_sign(cls):
        return OPIOSign(
            {
                "aimd_data": Artifact(Path),
                "log": Artifact(Path),
                "summary": BigParameter(dict),
            }
        )

    @OP.exec_sign_check
    def execute(self, op_in: OPIO) -> OPIO:
        print_banner("dptbflow train step 1: AIMD sampling")
        init_confs = op_in["init_confs"]
        aimd_config = op_in["aimd_config"]
        skip_aimd = op_in["skip_aimd"]
        dispatcher_config = op_in["dispatcher_config"]
        work_dir = Path("aimd")
        work_dir.mkdir(exist_ok=True)

        if dispatcher_config:
            versions = {}
            print("[dptbflow] AIMD software versions will be probed in the dispatched task environment.")
        else:
            versions = probe_versions(aimd_config.get("version_commands"), work_dir / "software_versions.log")
        tasks = []
        output_paths = []
        type_map = aimd_config.get("type_map", [])

        import shutil
        structure_suffixes = {".vasp", ".poscar", ".cif", ".pdb"}
        structure_confs = []
        aux_files = []
        for conf in init_confs:
            conf = Path(conf)
            if conf.suffix.lower() in structure_suffixes:
                structure_confs.append(conf)
            else:
                dst = work_dir / conf.name
                if not dst.exists():
                    shutil.copy2(conf, dst)
                output_paths.append(dst)
                aux_files.append(dst.resolve())
        init_confs = structure_confs if structure_confs else init_confs

        # Stage pseudopotential / orbital files provided via pp_orb so they
        # land in data.init alongside the AIMD data for downstream FP stages
        # and are visible from every actual AIMD task directory.
        pp_orb_files = op_in.get("pp_orb") or []
        for pp_file in pp_orb_files:
            pp_file = Path(pp_file)
            dst = work_dir / pp_file.name
            if not dst.exists():
                shutil.copy2(pp_file, dst)
            output_paths.append(dst)
            aux_files.append(dst.resolve())

        if skip_aimd:
            print("[dptbflow] skip_aimd=true, using provided init_confs as AIMD data.")
            output_paths = [Path(path) for path in init_confs]
        else:
            command = aimd_config.get("command") or dispatcher_config.get("command")
            if not command:
                raise ValueError("train.aimd.command is required when skip_aimd=false")
            run_abacus = _looks_like_abacus(command, aimd_config)
            task_dirs = []
            for idx, conf in enumerate(init_confs):
                conf = Path(conf)
                task_name = f"aimd_{idx:04d}_{conf.stem}"
                task_dir = work_dir / task_name
                with set_directory(task_dir):
                    safe_symlink("POSCAR", conf.resolve())
                    _stage_aux_files(aux_files, Path("."))
                    if run_abacus:
                        _prepare_abacus_inputs(conf.resolve(), aimd_config, type_map)
                    elif aimd_config.get("structure_name") == "STRU":
                        safe_symlink("STRU", conf.resolve())
                task_dirs.append(task_dir)

            if dispatcher_config:
                _materialize_task_symlinks(task_dirs)
                forward_files = _aimd_forward_files(task_dirs)
                backward_files = list(aimd_config.get("output_patterns", ["."])) + ["stdout.log", "stderr.log", "software_versions.log"]
                run_dispatcher_tasks(
                    dispatcher_config,
                    work_dir,
                    task_dirs,
                    _command_with_version_probe(command, aimd_config.get("version_commands")),
                    forward_files=forward_files,
                    backward_files=backward_files,
                )
            else:
                for task_dir in task_dirs:
                    with set_directory(task_dir):
                        ret, out, err = run_command(command, shell=True)
                        Path("stdout.log").write_text(out or "", encoding="utf-8")
                        Path("stderr.log").write_text(err or "", encoding="utf-8")
                        if ret != 0:
                            raise RuntimeError(f"AIMD command failed in {task_dir.name}: {command}\n{err}")

            for task_dir in task_dirs:
                if type_map:
                    try:
                        to_deepmd_labeled_system(task_dir / "POSCAR", task_dir / "data.000", type_map)
                    except Exception as exc:
                        print(f"[dptbflow] could not build labeled system for {task_dir.name}: {exc}")
                task_outputs = collect_outputs(aimd_config.get("output_patterns", ["."]), task_dir)
                output_paths.extend(task_outputs)
                tasks.append({"name": task_dir.name, "command": command, "outputs": [str(p) for p in task_outputs]})

        archive = pack_paths(output_paths, "aimd_data.tar.gz", work_dir)
        summary = {
            "step": "aimd",
            "skip_aimd": skip_aimd,
            "n_inputs": len(init_confs),
            "n_outputs": len(output_paths),
            "versions": versions,
            "tasks": tasks,
        }
        write_json_log(work_dir / "summary.json", summary)
        return OPIO({"aimd_data": archive, "log": (work_dir / "summary.json").absolute(), "summary": summary})


def _looks_like_abacus(command: str, config: dict) -> bool:
    if str(config.get("software", "")).lower() == "abacus":
        return True
    if str(config.get("structure_name", "")).upper() == "STRU":
        return True
    return "abacus" in command.lower()


def _stage_aux_files(aux_files: List[Path], task_dir: Path):
    for src in aux_files:
        src = Path(src)
        dst = task_dir / src.name
        if dst.exists() or dst.is_symlink():
            continue
        safe_symlink(dst, src.resolve())


def _aimd_forward_files(task_dirs: List[Path]) -> List[List[str]]:
    names = ["POSCAR", "STRU", "INPUT", "KPT"]
    per_task = []
    for task_dir in task_dirs:
        files = [name for name in names if (task_dir / name).exists()]
        files.extend(
            path.name
            for path in task_dir.iterdir()
            if path.is_file() and path.name.endswith((".upf", ".UPF", ".orb", ".ORB"))
        )
        per_task.append(sorted(set(files)))
    return per_task


def _materialize_task_symlinks(task_dirs: List[Path]):
    import shutil
    import tempfile

    for task_dir in task_dirs:
        for path in task_dir.iterdir():
            if not path.is_symlink():
                continue
            target = path.resolve()
            if not target.is_file():
                continue
            with tempfile.NamedTemporaryFile(dir=task_dir, delete=False) as tmp:
                tmp_path = Path(tmp.name)
            shutil.copy2(target, tmp_path)
            tmp_path.replace(path)


def _command_with_version_probe(command: str, version_commands: dict) -> str:
    import shlex

    if not version_commands:
        return command
    probes = ["rm -f software_versions.log"]
    for name, version_command in version_commands.items():
        probes.append(
            "printf {label} >> software_versions.log; "
            "({command}) >> software_versions.log 2>&1 || true".format(
                label=shlex.quote(f"[{name}] "),
                command=version_command,
            )
        )
    return "; ".join(probes + [command])


def _prepare_abacus_inputs(conf: Path, config: dict, type_map: List[str]):
    pp_files = list(config.get("fp_pp_files") or config.get("pp_files") or [])
    orb_files = list(config.get("fp_orb_files") or config.get("orb_files") or [])

    if not Path("STRU").exists():
        _write_abacus_stru(conf, pp_files, orb_files, type_map)
    if not Path("INPUT").exists():
        params = {
            **(config.get("fp_params") or {}),
            **(config.get("user_fp_params") or {}),
            **(config.get("input_params") or {}),
        }
        _write_abacus_input(params)
    if not Path("KPT").exists() and not config.get("use_kspacing", True):
        _write_abacus_kpt(config.get("k_points", [1, 1, 1, 0, 0, 0]))


def _write_abacus_stru(conf: Path, pp_files: List[str], orb_files: List[str], type_map: List[str]):
    if conf.name == "STRU":
        safe_symlink("STRU", conf)
        return
    if not pp_files:
        raise ValueError("ABACUS AIMD requires fp_pp_files/pp_files or an uploaded STRU file")
    import dpdata
    from dpgen.generator.lib.abacus_scf import make_abacus_scf_stru

    system = dpdata.System(str(conf), fmt="vasp/poscar", type_map=list(type_map) or None)
    text = make_abacus_scf_stru(
        system.data,
        fp_pp_files=pp_files,
        fp_orb_files=orb_files or None,
        type_map=list(type_map) or None,
        pporb=".",
    )
    Path("STRU").write_text(text, encoding="utf-8")


def _write_abacus_input(params: dict):
    merged = {
        "calculation": "md",
        "suffix": "dptbflow",
        "pseudo_dir": ".",
        "orbital_dir": ".",
        "basis_type": "lcao",
        "md_type": "nvt",
        "md_nstep": 10,
        "md_dt": 1.0,
        "md_tfirst": 300,
        "md_tlast": 300,
        "cal_force": 1,
        "cal_stress": 1,
        **params,
    }
    lines = ["INPUT_PARAMETERS"]
    lines.extend(f"{key} {value}" for key, value in merged.items())
    Path("INPUT").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_abacus_kpt(k_points):
    if len(k_points) != 6:
        raise ValueError("ABACUS k_points must contain 6 integers")
    text = "K_POINTS\n0\nGamma\n" + " ".join(str(item) for item in k_points) + "\n"
    Path("KPT").write_text(text, encoding="utf-8")
