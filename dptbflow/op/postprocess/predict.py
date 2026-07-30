import ast
from copy import deepcopy
import json
import shutil
import sys
import time
import types
from pathlib import Path
from typing import Dict

from dflow.python import Artifact, BigParameter, OP, OPIO, OPIOSign

from dptbflow.utils.dispatcher import run_dispatcher_tasks
from dptbflow.utils.fs import collect_outputs, pack_paths, safe_symlink, set_directory, unpack_archive
from dptbflow.utils.logging import print_banner, probe_versions, run_command, write_json_log


def _install_torch_scatter_fallback():
    try:
        import torch_scatter  # noqa: F401

        return False
    except (ImportError, OSError):
        pass

    import torch

    def expand_index(index, src, dim):
        if index.dim() == 1:
            shape = [1] * src.dim()
            shape[dim] = index.numel()
            index = index.view(shape)
        while index.dim() < src.dim():
            index = index.unsqueeze(-1)
        return index.expand_as(src)

    def scatter(src, index, dim=-1, out=None, dim_size=None, reduce="sum"):
        dim = dim if dim >= 0 else src.dim() + dim
        index = expand_index(index.to(dtype=torch.long, device=src.device), src, dim)
        if out is None:
            size = list(src.shape)
            inferred_size = int(index.max().item()) + 1 if index.numel() else 0
            size[dim] = inferred_size if dim_size is None else int(dim_size)
            out = src.new_zeros(size)
        if reduce in {"sum", "add"}:
            return out.scatter_add_(dim, index, src)
        if reduce == "mean":
            result = out.scatter_add_(dim, index, src)
            count = src.new_zeros(result.shape)
            count.scatter_add_(dim, index, torch.ones_like(src))
            return result / count.clamp_min_(1)
        raise NotImplementedError(f"torch_scatter fallback does not support reduce={reduce!r}")

    module = types.ModuleType("torch_scatter")
    module.scatter = scatter
    module.scatter_sum = lambda src, index, dim=-1, out=None, dim_size=None: scatter(
        src, index, dim=dim, out=out, dim_size=dim_size, reduce="sum"
    )
    module.scatter_add = module.scatter_sum
    module.scatter_mean = lambda src, index, dim=-1, out=None, dim_size=None: scatter(
        src, index, dim=dim, out=out, dim_size=dim_size, reduce="mean"
    )
    sys.modules["torch_scatter"] = module
    print("[dptbflow] using PyTorch torch_scatter fallback because the binary extension is unavailable")
    return True


def _tb_system_class():
    _install_torch_scatter_fallback()
    from dptb.postprocess.unified import TBSystem

    return TBSystem


def _parse_sequence(value, default=None):
    if value is None:
        return default
    if isinstance(value, str):
        return ast.literal_eval(value)
    return value


def _parse_kpath(kpath):
    parsed = _parse_sequence(kpath)
    kpath_values = []
    labels = []
    for idx, item in enumerate(parsed):
        label = item[4]
        n_points = 1 if idx == len(parsed) - 1 else int(item[3])
        kpath_values.append([round(float(item[0]), 6), round(float(item[1]), 6), round(float(item[2]), 6), n_points])
        labels.append(label)
    return {"method": "abacus", "kpath": kpath_values, "klabels": labels}


def _eigen_solver_options(options):
    solver_options = {"eig_solver": options.get("eig_solver", "numpy")}
    if options.get("ill_threshold") is not None:
        solver_options["ill_threshold"] = float(options["ill_threshold"])
    if options.get("ill_pad_value") is not None:
        solver_options["ill_pad_value"] = float(options["ill_pad_value"])
    return solver_options


def _options_with_override_overlap(options, overlap_path):
    configured = deepcopy(options)
    if overlap_path is None:
        return configured
    for target_options in configured.values():
        if isinstance(target_options, dict):
            target_options["override_overlap"] = str(overlap_path)
    return configured


def _load_override_overlaps(archive_path, work_dir, structures):
    if not archive_path:
        return [None] * len(structures)
    root = work_dir / "override_overlaps"
    unpack_archive(archive_path, root)
    manifest_path = root / "overlap_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("automatic overlap archive is missing overlap_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_index = {int(item["index"]): item for item in manifest}
    resolved = []
    for idx, structure in enumerate(structures):
        item = by_index.get(idx)
        if item is None or item.get("source_name") != Path(structure).name:
            matches = [entry for entry in manifest if entry.get("source_name") == Path(structure).name]
            if len(matches) != 1:
                raise RuntimeError(f"cannot match automatic overlap to structure {structure}")
            item = matches[0]
        overlap_path = (root / item["overlap_path"]).absolute()
        if not overlap_path.exists():
            raise FileNotFoundError(f"automatic overlap file not found: {overlap_path}")
        resolved.append(overlap_path)
    return resolved


def _predict_hamiltonian(model, structure, options, work_dir):
    import numpy as np
    TBSystem = _tb_system_class()

    k_points = _parse_sequence(options.get("k_points", "[[0,0,0]]"))
    override_overlap = options.get("override_overlap")
    tbsystem = TBSystem(
        data=str(structure),
        calculator=str(model),
        override_overlap=str(override_overlap) if override_overlap else None,
    )
    hk, sk = tbsystem.calculator.get_hk(atomic_data=tbsystem.data, k_points=k_points)
    stamp = int(time.time())
    h_path = work_dir / f"predicted_hamiltonian_{structure.stem}_{stamp}.npy"
    np.save(h_path, hk.detach().cpu().numpy())
    result = {"hamiltonian": str(h_path)}
    if sk is not None:
        s_path = work_dir / f"predicted_overlap_{structure.stem}_{stamp}.npy"
        np.save(s_path, sk.detach().cpu().numpy())
        result["overlap"] = str(s_path)
    return result


def _predict_dos(model, structure, options, work_dir):
    TBSystem = _tb_system_class()

    tbsystem = TBSystem(
        data=str(structure),
        calculator=str(model),
        override_overlap=options.get("override_overlap"),
    )
    solver_options = _eigen_solver_options(options)
    efermi = options.get("efermi")
    if efermi is not None:
        tbsystem.set_efermi(float(efermi))
    elif options.get("nel_atom") is not None:
        tbsystem.set_electrons(nel_atom=options["nel_atom"])
        efermi = tbsystem.get_efermi(
            kmesh=_parse_sequence(options.get("fermi_kmesh"), _parse_sequence(options.get("kmesh"), [5, 5, 5])),
            is_gamma_center=options.get("is_gamma_center", True),
            smearing_method=options.get("fermi_smearing_method", "FD"),
            **solver_options,
        )
    else:
        efermi = 0.0

    dos = tbsystem.get_dos(
        kmesh=_parse_sequence(options.get("kmesh"), [5, 5, 5]),
        is_gamma_center=options.get("is_gamma_center", True),
        erange=_parse_sequence(options.get("erange"), [-10, 10]),
        npts=int(options.get("npts", 100)),
        smearing=options.get("smearing", "gaussian"),
        sigma=float(options.get("sigma", 0.05)),
        pdos=bool(options.get("pdos", False)),
        **solver_options,
    )
    stamp = int(time.time())
    data_path = work_dir / f"dos_{structure.stem}_{stamp}.npz"
    image_path = work_dir / f"dos_{structure.stem}_{stamp}.png"
    dos.save(str(data_path))
    dos.plot(
        filename=str(image_path),
        show=False,
        xlim=_parse_sequence(options.get("xlim"), None),
        plot_pdos=bool(options.get("plot_pdos", False)),
        selected_orbitals=_parse_sequence(options.get("selected_orbitals"), None),
    )
    return {"dos": str(data_path), "image": str(image_path), "fermi_level": float(efermi)}


def _predict_band(model, structure, options, work_dir):
    TBSystem = _tb_system_class()

    tbsystem = TBSystem(
        data=str(structure),
        calculator=str(model),
        override_overlap=options.get("override_overlap"),
    )
    solver_options = _eigen_solver_options(options)
    if options.get("nel_atom") is not None:
        tbsystem.set_electrons(nel_atom=options["nel_atom"])
    if options.get("efermi") is not None:
        efermi = float(options.get("efermi"))
        tbsystem.set_efermi(efermi)
    elif options.get("kmesh"):
        efermi = tbsystem.get_efermi(
            kmesh=_parse_sequence(options.get("kmesh")),
            is_gamma_center=options.get("is_gamma_center", True),
            smearing_method=options.get("smearing_method", "FD"),
            **solver_options,
        )
    else:
        efermi = options.get("efermi", 0.0)
    band = tbsystem.get_bands(
        kpath_config=_parse_kpath(options["kpath"]),
        reuse=False,
        **solver_options,
    )
    stamp = int(time.time())
    data_path = work_dir / f"bandstructure_{structure.stem}_{stamp}"
    image_path = work_dir / f"band_{structure.stem}_{stamp}.png"
    band.save(data_path)
    band.plot(filename=image_path, emin=options.get("emin", -25), emax=options.get("emax", 8))
    return {"band_structure": str(data_path) + ".npz", "image": str(image_path), "fermi_level": float(efermi)}


class RunDeePTBPredict(OP):
    @classmethod
    def get_input_sign(cls):
        return OPIOSign(
            {
                "relaxed_systems": Artifact(Path),
                "deeptb_model": Artifact(Path),
                "override_overlaps": Artifact(Path, optional=True),
                "predict_config": BigParameter(dict),
                "dispatcher_config": BigParameter(dict),
            }
        )

    @classmethod
    def get_output_sign(cls):
        return OPIOSign(
            {
                "predict_results": Artifact(Path),
                "log": Artifact(Path),
                "summary": BigParameter(dict),
            }
        )

    @OP.exec_sign_check
    def execute(self, op_in: OPIO) -> OPIO:
        print_banner("dptbflow postprocess final step: DeePTB prediction")
        config = op_in["predict_config"]
        dispatcher_config = op_in["dispatcher_config"]
        work_dir = Path("post_predict")
        work_dir.mkdir(exist_ok=True)
        versions = probe_versions(config.get("version_commands"), work_dir / "software_versions.log")
        unpacked = unpack_archive(op_in["relaxed_systems"], work_dir / "structures")
        structures = [p for p in unpacked if p.is_file()]
        model = Path(op_in["deeptb_model"]).absolute()
        targets = config.get("targets", ["hamiltonian"])
        options = config.get("options", {})
        override_overlaps = _load_override_overlaps(
            op_in.get("override_overlaps"), work_dir, structures
        )

        command = config.get("command") or dispatcher_config.get("command")
        if command and any(override_overlaps):
            raise ValueError(
                "postprocess.auto_override_overlap cannot be combined with postprocess.predict.command; "
                "use the built-in DeePTB prediction path so override_overlap can be injected"
            )
        results = []
        command_result = None
        if dispatcher_config:
            results, command_result = _run_predict_with_dispatcher(
                dispatcher_config,
                work_dir,
                model,
                structures,
                config,
                command,
                targets,
                options,
                override_overlaps,
            )
        else:
            with set_directory(work_dir):
                if command:
                    safe_symlink(model.name, model)
                    ret, out, err = run_command(command, shell=True)
                    Path("stdout.log").write_text(out or "", encoding="utf-8")
                    Path("stderr.log").write_text(err or "", encoding="utf-8")
                    command_result = {
                        "command": command,
                        "return_code": ret,
                        "stdout_log": str(Path("stdout.log").absolute()),
                        "stderr_log": str(Path("stderr.log").absolute()),
                    }
                    if ret != 0:
                        raise RuntimeError(f"DeePTB predict command failed: {command}\n{err}")
                else:
                    results = _run_predict_locally(model, structures, targets, options, override_overlaps)

        Path(work_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        outputs = collect_outputs(config.get("output_patterns", ["results", "results.json", "*.log"]), work_dir)
        if command_result is not None:
            command_result["outputs"] = [str(path) for path in outputs]
        archive = pack_paths(outputs, "predict_results.tar.gz", work_dir)
        summary = {
            "step": "postprocess_predict",
            "targets": targets,
            "n_structures": len(structures),
            "versions": versions,
            "results": results,
        }
        if command_result is not None:
            summary["command"] = command_result
        write_json_log(work_dir / "summary.json", summary)
        return OPIO({"predict_results": archive, "log": (work_dir / "summary.json").absolute(), "summary": summary})


def _run_predict_locally(model, structures, targets, options, override_overlaps=None):
    results = []
    override_overlaps = override_overlaps or [None] * len(structures)
    for structure, overlap_path in zip(structures, override_overlaps):
        structure = structure.absolute()
        item: Dict = {"structure": str(structure), "targets": {}}
        for target in targets:
            target_options = dict(options.get(target, {}))
            if overlap_path is not None:
                target_options["override_overlap"] = str(overlap_path)
            target_dir = Path("results") / structure.stem / target
            target_dir.mkdir(parents=True, exist_ok=True)
            if target == "hamiltonian":
                item["targets"][target] = _predict_hamiltonian(model, structure, target_options, target_dir)
            elif target == "dos":
                item["targets"][target] = _predict_dos(model, structure, target_options, target_dir)
            elif target == "band":
                item["targets"][target] = _predict_band(model, structure, target_options, target_dir)
            else:
                raise ValueError(f"unknown postprocess target: {target}")
        results.append(item)
    return results


def _run_predict_with_dispatcher(
    dispatcher_config,
    work_dir,
    model,
    structures,
    config,
    command,
    targets,
    options,
    override_overlaps=None,
):
    task_root = work_dir / "tasks"
    task_root.mkdir(parents=True, exist_ok=True)
    if command:
        task_dir = task_root / "predict_command"
        task_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(model, task_dir / model.name)
        structures_dir = task_dir / "structures"
        structures_dir.mkdir(exist_ok=True)
        for structure in structures:
            shutil.copy2(structure, structures_dir / Path(structure).name)
        run_dispatcher_tasks(
            dispatcher_config,
            task_root,
            [task_dir],
            command,
            forward_files=[model.name, "structures"],
            backward_files=list(config.get("output_patterns", ["results", "results.json", "*.log"])) + ["stdout.log", "stderr.log"],
        )
        for output in collect_outputs(config.get("output_patterns", ["results", "results.json", "*.log"]), task_dir):
            dst = work_dir / output.name
            if output.is_dir():
                shutil.copytree(output, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(output, dst)
        for log_name in ("stdout.log", "stderr.log"):
            log_path = task_dir / log_name
            if log_path.exists():
                shutil.copy2(log_path, work_dir / log_name)
        command_result = {
            "command": command,
            "return_code": 0,
            "stdout_log": str((task_dir / "stdout.log").absolute()),
            "stderr_log": str((task_dir / "stderr.log").absolute()),
        }
        return [], command_result

    task_dirs = []
    forward_files = []
    if not structures:
        return [], None
    override_overlaps = override_overlaps or [None] * len(structures)
    for idx, (structure, overlap_path) in enumerate(zip(structures, override_overlaps)):
        structure = Path(structure)
        task_dir = task_root / f"predict_{idx:04d}_{structure.stem}"
        task_dir.mkdir(parents=True, exist_ok=True)
        structure_name = f"input_structure{structure.suffix}"
        shutil.copy2(model, task_dir / model.name)
        shutil.copy2(structure, task_dir / structure_name)
        task_options = options
        overlap_name = None
        if overlap_path is not None:
            overlap_name = "override_overlap.h5"
            shutil.copy2(overlap_path, task_dir / overlap_name)
            task_options = _options_with_override_overlap(options, overlap_name)
        payload = {
            "model": model.name,
            "structure": structure_name,
            "source_structure": str(structure),
            "targets": targets,
            "options": task_options,
        }
        (task_dir / "predict_input.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        (task_dir / "run_predict.py").write_text(_REMOTE_PREDICT_SCRIPT, encoding="utf-8")
        task_dirs.append(task_dir)
        task_forward_files = ["run_predict.py", "predict_input.json", model.name, structure_name]
        if overlap_name:
            task_forward_files.append(overlap_name)
        forward_files.append(task_forward_files)

    run_dispatcher_tasks(
        dispatcher_config,
        task_root,
        task_dirs,
        "python run_predict.py",
        forward_files=forward_files,
        backward_files=["results", "result.json", "stdout.log", "stderr.log"],
    )

    results = []
    results_dir = work_dir / "results"
    for task_dir in task_dirs:
        result_path = task_dir / "result.json"
        if result_path.exists():
            results.append(json.loads(result_path.read_text(encoding="utf-8")))
        task_results = task_dir / "results"
        if task_results.exists():
            shutil.copytree(task_results, results_dir, dirs_exist_ok=True)
    return results, None


_REMOTE_PREDICT_SCRIPT = r'''
import ast
import json
import time
from pathlib import Path


def parse_sequence(value, default=None):
    if value is None:
        return default
    if isinstance(value, str):
        return ast.literal_eval(value)
    return value


def parse_kpath(kpath):
    parsed = parse_sequence(kpath)
    kpath_values = []
    labels = []
    for idx, item in enumerate(parsed):
        labels.append(item[4])
        n_points = 1 if idx == len(parsed) - 1 else int(item[3])
        kpath_values.append([round(float(item[0]), 6), round(float(item[1]), 6), round(float(item[2]), 6), n_points])
    return {"method": "abacus", "kpath": kpath_values, "klabels": labels}


def eigen_solver_options(options):
    solver_options = {"eig_solver": options.get("eig_solver", "numpy")}
    if options.get("ill_threshold") is not None:
        solver_options["ill_threshold"] = float(options["ill_threshold"])
    if options.get("ill_pad_value") is not None:
        solver_options["ill_pad_value"] = float(options["ill_pad_value"])
    return solver_options


def predict_hamiltonian(model, structure, options, work_dir):
    import numpy as np
    from dptb.postprocess.unified import TBSystem

    override_overlap = options.get("override_overlap")
    tbsystem = TBSystem(data=str(structure), calculator=str(model), override_overlap=str(override_overlap) if override_overlap else None)
    hk, sk = tbsystem.calculator.get_hk(atomic_data=tbsystem.data, k_points=parse_sequence(options.get("k_points", "[[0,0,0]]")))
    stamp = int(time.time())
    h_path = work_dir / f"predicted_hamiltonian_{structure.stem}_{stamp}.npy"
    np.save(h_path, hk.detach().cpu().numpy())
    result = {"hamiltonian": str(h_path)}
    if sk is not None:
        s_path = work_dir / f"predicted_overlap_{structure.stem}_{stamp}.npy"
        np.save(s_path, sk.detach().cpu().numpy())
        result["overlap"] = str(s_path)
    return result


def predict_dos(model, structure, options, work_dir):
    from dptb.postprocess.unified import TBSystem

    tbsystem = TBSystem(data=str(structure), calculator=str(model), override_overlap=options.get("override_overlap"))
    solver_options = eigen_solver_options(options)
    efermi = options.get("efermi")
    if efermi is not None:
        tbsystem.set_efermi(float(efermi))
    elif options.get("nel_atom") is not None:
        tbsystem.set_electrons(nel_atom=options["nel_atom"])
        efermi = tbsystem.get_efermi(kmesh=parse_sequence(options.get("fermi_kmesh"), parse_sequence(options.get("kmesh"), [5, 5, 5])), is_gamma_center=options.get("is_gamma_center", True), smearing_method=options.get("fermi_smearing_method", "FD"), **solver_options)
    else:
        efermi = 0.0
    dos = tbsystem.get_dos(kmesh=parse_sequence(options.get("kmesh"), [5, 5, 5]), is_gamma_center=options.get("is_gamma_center", True), erange=parse_sequence(options.get("erange"), [-10, 10]), npts=int(options.get("npts", 100)), smearing=options.get("smearing", "gaussian"), sigma=float(options.get("sigma", 0.05)), pdos=bool(options.get("pdos", False)), **solver_options)
    stamp = int(time.time())
    data_path = work_dir / f"dos_{structure.stem}_{stamp}.npz"
    image_path = work_dir / f"dos_{structure.stem}_{stamp}.png"
    dos.save(str(data_path))
    dos.plot(filename=str(image_path), show=False, xlim=parse_sequence(options.get("xlim"), None), plot_pdos=bool(options.get("plot_pdos", False)), selected_orbitals=parse_sequence(options.get("selected_orbitals"), None))
    return {"dos": str(data_path), "image": str(image_path), "fermi_level": float(efermi)}


def predict_band(model, structure, options, work_dir):
    from dptb.postprocess.unified import TBSystem

    tbsystem = TBSystem(data=str(structure), calculator=str(model), override_overlap=options.get("override_overlap"))
    solver_options = eigen_solver_options(options)
    if options.get("nel_atom") is not None:
        tbsystem.set_electrons(nel_atom=options["nel_atom"])
    if options.get("efermi") is not None:
        efermi = float(options.get("efermi"))
        tbsystem.set_efermi(efermi)
    elif options.get("kmesh"):
        efermi = tbsystem.get_efermi(kmesh=parse_sequence(options.get("kmesh")), is_gamma_center=options.get("is_gamma_center", True), smearing_method=options.get("smearing_method", "FD"), **solver_options)
    else:
        efermi = options.get("efermi", 0.0)
    band = tbsystem.get_bands(kpath_config=parse_kpath(options["kpath"]), reuse=False, **solver_options)
    stamp = int(time.time())
    data_path = work_dir / f"bandstructure_{structure.stem}_{stamp}"
    image_path = work_dir / f"band_{structure.stem}_{stamp}.png"
    band.save(data_path)
    band.plot(filename=image_path, emin=options.get("emin", -25), emax=options.get("emax", 8))
    return {"band_structure": str(data_path) + ".npz", "image": str(image_path), "fermi_level": float(efermi)}


payload = json.loads(Path("predict_input.json").read_text())
model = Path(payload["model"]).absolute()
structure = Path(payload["structure"]).absolute()
item = {"structure": str(structure), "targets": {}}
for target in payload["targets"]:
    target_dir = Path("results") / structure.stem / target
    target_dir.mkdir(parents=True, exist_ok=True)
    options = payload.get("options", {}).get(target, {})
    if target == "hamiltonian":
        item["targets"][target] = predict_hamiltonian(model, structure, options, target_dir)
    elif target == "dos":
        item["targets"][target] = predict_dos(model, structure, options, target_dir)
    elif target == "band":
        item["targets"][target] = predict_band(model, structure, options, target_dir)
    else:
        raise ValueError(f"unknown postprocess target: {target}")
Path("result.json").write_text(json.dumps(item, indent=2))
'''
