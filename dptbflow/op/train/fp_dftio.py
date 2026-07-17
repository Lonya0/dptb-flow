from pathlib import Path
from typing import Dict, List

from dflow.python import Artifact, BigParameter, OP, OPIO, OPIOSign

from dptbflow.utils.fs import collect_outputs, pack_paths, safe_symlink, set_directory, unpack_archive
from dptbflow.utils.logging import print_banner, probe_versions, run_command, write_json_log


def _find_task_dirs(root: Path) -> List[Path]:
    """Locate ABACUS FP task directories produced by DPGEN.

    DPGEN writes each FP task under ``iter.*/02.fp/task.*/`` containing an
    ``OUT.ABACUS`` subdirectory. When ``out_mat_hs2`` is enabled, the output
    holds ``data-HR-sparse_SPIN0.csr`` (Hamiltonian) and
    ``data-SR-sparse_SPIN0.csr`` (overlap) sparse-matrix files that dftio's
    AbacusParser can parse.
    """
    out_dirs = list(root.rglob("OUT.ABACUS"))
    task_dirs = []
    for out_dir in out_dirs:
        has_csr = any(out_dir.glob("data-HR-sparse_SPIN0.csr")) or any(
            out_dir.glob("data-SR-sparse_SPIN0.csr")
        )
        has_dat = any(out_dir.glob("data-*-H")) or any(out_dir.glob("data-*-S"))
        if has_csr or has_dat:
            task_dirs.append(out_dir.parent)
    return sorted(set(task_dirs))


def _version_commands(config: Dict, names: List[str]) -> Dict:
    configured = config.get("version_commands") or {}
    return {name: configured[name] for name in names if name in configured}


class RunFP(OP):
    @classmethod
    def get_input_sign(cls):
        return OPIOSign(
            {
                "sampled_data": Artifact(Path),
                "fp_dftio_config": BigParameter(dict),
            }
        )

    @classmethod
    def get_output_sign(cls):
        return OPIOSign(
            {
                "fp_data": Artifact(Path),
                "log": Artifact(Path),
                "summary": BigParameter(dict),
            }
        )

    @OP.exec_sign_check
    def execute(self, op_in: OPIO) -> OPIO:
        print_banner("dptbflow train step 3a: FP generation")
        config = op_in["fp_dftio_config"]
        work_dir = Path("fp")
        work_dir.mkdir(exist_ok=True)
        versions = probe_versions(_version_commands(config, ["abacus", "fp"]), work_dir / "software_versions.log")
        unpack_archive(op_in["sampled_data"], work_dir / "sampled_data")

        sampled_root = work_dir / "sampled_data"
        task_dirs = [path.absolute() for path in _find_task_dirs(sampled_root)]

        fp_command = config.get("fp_command")
        run_fp_command = bool(fp_command) and (bool(config.get("rerun_fp", False)) or not task_dirs)

        command_results = []
        with set_directory(work_dir):
            if run_fp_command:
                ret, out, err = run_command(fp_command, shell=True)
                Path("fp.stdout.log").write_text(out or "", encoding="utf-8")
                Path("fp.stderr.log").write_text(err or "", encoding="utf-8")
                command_results.append({"label": "fp", "command": fp_command, "return_code": ret})
                if ret != 0:
                    raise RuntimeError(f"fp command failed: {fp_command}\n{err}")
            elif fp_command:
                print("[dptbflow] existing DPGEN FP task dirs found; skipping fp_command.")
                command_results.append({"label": "fp", "command": fp_command, "skipped": True})
            else:
                print("[dptbflow] fp_command is not configured; passing sampled_data through.")

        summary = {
            "step": "fp",
            "commands": command_results,
            "n_input_task_dirs": len(task_dirs),
            "versions": versions,
        }
        write_json_log(work_dir / "summary.json", summary)
        outputs = collect_outputs(
            config.get(
                "fp_output_patterns",
                ["sampled_data", "summary.json", "fp.stdout.log", "fp.stderr.log", "software_versions.log"],
            ),
            work_dir,
        )
        summary["n_outputs"] = len(outputs)
        write_json_log(work_dir / "summary.json", summary)
        archive = pack_paths(outputs, "fp_data.tar.gz", work_dir)
        return OPIO({"fp_data": archive, "log": (work_dir / "summary.json").absolute(), "summary": summary})


class RunDftio(OP):
    @classmethod
    def get_input_sign(cls):
        return OPIOSign(
            {
                "fp_data": Artifact(Path),
                "fp_dftio_config": BigParameter(dict),
            }
        )

    @classmethod
    def get_output_sign(cls):
        return OPIOSign(
            {
                "training_data": Artifact(Path),
                "log": Artifact(Path),
                "summary": BigParameter(dict),
            }
        )

    @OP.exec_sign_check
    def execute(self, op_in: OPIO) -> OPIO:
        print_banner("dptbflow train step 3b: dftio dataset generation")
        config = op_in["fp_dftio_config"]
        work_dir = Path("dftio")
        work_dir.mkdir(exist_ok=True)
        versions = probe_versions(_version_commands(config, ["dftio"]), work_dir / "software_versions.log")
        unpack_archive(op_in["fp_data"], work_dir / "fp_data")

        fp_root = work_dir / "fp_data"
        if (fp_root / "sampled_data").exists():
            safe_symlink(work_dir / "sampled_data", fp_root / "sampled_data")
        task_dirs = [path.absolute() for path in _find_task_dirs(fp_root)]

        dftio_command = config.get("dftio_command")
        dftio_parse_args = dict(config.get("dftio_parse_args") or {})
        run_dftio_command = bool(dftio_command) and bool(config.get("run_dftio_command", False))

        command_results = []
        with set_directory(work_dir):
            if run_dftio_command:
                ret, out, err = run_command(dftio_command, shell=True)
                Path("dftio.stdout.log").write_text(out or "", encoding="utf-8")
                Path("dftio.stderr.log").write_text(err or "", encoding="utf-8")
                command_results.append({"label": "dftio", "command": dftio_command, "return_code": ret})
                if ret != 0:
                    raise RuntimeError(f"dftio command failed: {dftio_command}\n{err}")
            elif dftio_command:
                print("[dptbflow] using built-in dftio parser; skipping dftio_command.")
                command_results.append({"label": "dftio", "command": dftio_command, "skipped": True})

            if task_dirs:
                convert_root = Path("dftio_converted")
                convert_root.mkdir(exist_ok=True)
                n_converted = _run_dftio_parse(task_dirs, convert_root, dftio_parse_args)
                _write_info_jsons(convert_root)
                command_results.append(
                    {
                        "label": "dftio_parse",
                        "n_dirs": len(task_dirs),
                        "n_converted": n_converted,
                    }
                )
            else:
                print("[dptbflow] no ABACUS task dirs with H/S data found; skipping dftio parse.")

        summary = {
            "step": "dftio",
            "commands": command_results,
            "n_task_dirs": len(task_dirs),
            "versions": versions,
        }
        write_json_log(work_dir / "summary.json", summary)
        outputs = collect_outputs(config.get("dftio_output_patterns", config.get("output_patterns", ["."])), work_dir)
        summary["n_outputs"] = len(outputs)
        write_json_log(work_dir / "summary.json", summary)
        archive = pack_paths(outputs, "training_data.tar.gz", work_dir)
        return OPIO({"training_data": archive, "log": (work_dir / "summary.json").absolute(), "summary": summary})


class RunFPDftio(RunDftio):
    """Deprecated alias; new workflows use separate RunFP and RunDftio OPs."""


def _run_dftio_parse(task_dirs, convert_root: Path, parse_args: Dict) -> int:
    """Convert ABACUS Hamiltonian/overlap outputs into DeePTB datasets.

    Uses dftio's ``ParserRegister(mode="abacus")`` (the AbacusParser) which
    accepts a list of raw data folders and writes ``cell.dat``/
    ``positions.dat``/``atomic_numbers.dat``/``pbc.dat``/``basis.dat``/
    ``hamiltonians.h5``/``overlaps.h5``/``kpoints.npy``/``eigenvalues.npy``
    into an output directory per frame. This mirrors the negfflow
    ConvertOnlyOverlap OP and the dftio CLI ``parse`` subcommand.
    """
    from dftio.io.parse import ParserRegister

    root = [str(d) for d in task_dirs]
    prefix = parse_args.pop("prefix", "frame")
    defaults = {
        "command": "parse",
        "log_level": 20,
        "log_path": None,
        "mode": "abacus",
        "num_workers": 1,
        "root": root,
        "prefix": prefix,
        "outroot": str(convert_root),
        "format": "dat",
        "hamiltonian": True,
        "overlap": True,
        "density_matrix": False,
        "eigenvalue": False,
        "band_index_min": 0,
        "energy": False,
    }
    args = {**defaults, **parse_args}
    args["outroot"] = str(convert_root)
    args["root"] = root
    parser = ParserRegister(**args)
    n = 0
    for i in range(len(parser)):
        parser.write(idx=i, **args)
        n += 1
    return n


def _write_info_jsons(convert_root: Path):
    """Write ``info.json`` in each converted dataset subfolder.

    dptb's ``DefaultDataset`` requires an ``info.json`` describing
    ``nframes``, ``pos_type`` and ``pbc`` in each trajectory folder.
    dftio's ``write_dat`` writes structure/block files but not ``info.json``,
    so we synthesize it here for each subdirectory produced.
    """
    import json

    for sub in convert_root.iterdir():
        if not sub.is_dir():
            continue
        info_path = sub / "info.json"
        if info_path.exists():
            continue
        # Count frames from hamiltonians.h5 groups; fallback to 1
        nframes = 1
        ham_file = sub / "hamiltonians.h5"
        if ham_file.exists():
            try:
                import h5py

                with h5py.File(ham_file, "r") as fid:
                    nframes = len(fid.keys())
            except Exception:
                pass
        info = {
            "nframes": nframes,
            "pos_type": "cart",
            "pbc": True,
        }
        with info_path.open("w", encoding="utf-8") as fp:
            json.dump(info, fp, indent=2)
        print(f"[dptbflow] wrote {info_path}")
