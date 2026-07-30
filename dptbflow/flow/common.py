import os
import importlib.util
from copy import deepcopy
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from dflow import Step
from dflow.python import OP, PythonOPTemplate

from dptbflow.utils.artifact import get_artifact_from_uri, upload_artifact_and_print_uri
from dptbflow.utils.executor import init_executor
from dptbflow.utils.fs import patch_symlink_copy_fallback


def inject_bohrium_credentials(config: Dict):
    """Inject Bohrium credentials into dflow's Bohrium plugin config."""
    bohrium_config = config.get("bohrium_config")
    if not bohrium_config:
        return

    try:
        from dflow.plugins import bohrium
    except ImportError:
        return

    if bohrium_config.get("username"):
        bohrium.config["username"] = bohrium_config["username"]
    if bohrium_config.get("password"):
        bohrium.config["password"] = bohrium_config["password"]
    if bohrium_config.get("project_id"):
        bohrium.config["project_id"] = str(bohrium_config["project_id"])

    for step_config in config.get("step_configs", {}).values():
        executor = step_config.get("executor") if isinstance(step_config, dict) else None
        if not executor or executor.get("type") != "dispatcher":
            continue
        machine_dict = executor.get("machine_dict")
        if not machine_dict or machine_dict.get("context_type") != "Bohrium":
            continue
        remote_profile = machine_dict.setdefault("remote_profile", {})
        if "email" not in remote_profile and bohrium_config.get("username"):
            remote_profile["email"] = bohrium_config["username"]
        if "password" not in remote_profile and bohrium_config.get("password"):
            remote_profile["password"] = bohrium_config["password"]
        if "program_id" not in remote_profile and bohrium_config.get("project_id"):
            remote_profile["program_id"] = int(bohrium_config["project_id"])


def build_dispatcher_config(config: Dict, step_config_key: str, default_command: Optional[str] = None) -> Dict:
    """Build an OP-internal dpdispatcher config from a dflow step config.

    This mirrors the train/DPGEN pattern: the outer PythonOP may run in dflow
    debug mode, while the real compute command is submitted through
    dpdispatcher using the same Bohrium machine definition.
    """
    from dflow import config as dflow_config

    if dflow_config.get("mode") == "debug":
        return {}

    inject_bohrium_credentials(config)
    step_config = config.get("step_configs", {}).get(step_config_key, {})
    executor = step_config.get("executor")
    if not executor or executor.get("type") != "dispatcher":
        return {}

    machine_dict = deepcopy(executor.get("machine_dict", {}))
    resources = {"number_node": 1, "cpu_per_node": 1, "gpu_per_node": 0, "group_size": 1}
    slice_config = step_config.get("template_slice_config", {})
    if "group_size" in slice_config:
        resources["group_size"] = slice_config["group_size"]

    if machine_dict.get("context_type") == "Bohrium":
        input_data = machine_dict.setdefault("remote_profile", {}).setdefault("input_data", {})
        image = step_config.get("template_config", {}).get("image")
        if image and not input_data.get("image_name"):
            input_data["image_name"] = image

    return {
        "machine": machine_dict,
        "resources": resources,
        "command": step_config.get("command", default_command),
        "clean": executor.get("clean", True),
    }


def normalize_paths(paths, prefix=".") -> List[str]:
    if paths is None:
        return []
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    return [str(Path(prefix) / path) for path in paths]


def input_confs_artifact(config: Dict):
    inputs = config["inputs"]
    if inputs.get("init_confs_uri"):
        return get_artifact_from_uri(inputs["init_confs_uri"])
    paths = normalize_paths(inputs.get("init_confs_paths"), inputs.get("init_confs_prefix", "."))
    if not paths:
        raise ValueError("inputs.init_confs_paths or inputs.init_confs_uri must be provided")
    return upload_artifact_and_print_uri(paths, "init_confs")


def optional_file_artifact(config: Dict, uri_key: str, path_key: str, name: str):
    inputs = config["inputs"]
    if inputs.get(uri_key):
        return get_artifact_from_uri(inputs[uri_key])
    if inputs.get(path_key):
        return upload_artifact_and_print_uri(inputs[path_key], name)
    return None


def pp_orb_artifact(config: Dict):
    """Upload pseudopotential / orbital files (pp/orb) as a single artifact.

    Resolved from ``inputs.pp_orb_uri`` (an uploaded artifact URI) or, by
    default, from ``inputs.pp_orb_paths`` joined with
    ``inputs.init_confs_prefix``. Returns ``None`` when no pp/orb files are
    provided, so callers can treat the artifact as optional.
    """
    inputs = config["inputs"]
    if inputs.get("pp_orb_uri"):
        return get_artifact_from_uri(inputs["pp_orb_uri"])
    paths = normalize_paths(
        inputs.get("pp_orb_paths"),
        inputs.get("init_confs_prefix", "."),
    )
    return upload_paths(paths, "pp_orb")


def upload_paths(paths: Optional[Iterable[str]], name: str):
    if not paths:
        return None
    return upload_artifact_and_print_uri(list(paths), name)


def _python_package_paths(package_names: Iterable[str]) -> List[os.PathLike]:
    """Resolve importable package names into directories for PythonOPTemplate.

    This mirrors the package-upload pattern used by dflow-based projects such
    as dpgen2: users name importable packages, and the workflow uploads their
    package directories so remote PythonOP scripts can import them even when
    the execution image does not provide those packages.
    """
    packages: List[os.PathLike] = []
    seen = set()
    for package_name in package_names:
        try:
            spec = importlib.util.find_spec(package_name)
        except (ImportError, AttributeError, ValueError):
            spec = None
        if spec is None or spec.submodule_search_locations is None:
            continue
        for location in spec.submodule_search_locations:
            path = Path(location).resolve()
            if path in seen:
                continue
            seen.add(path)
            packages.append(path)
    return packages


def upload_python_package(
    extra: Optional[List[os.PathLike]] = None,
    package_names: Optional[Iterable[str]] = None,
) -> List[os.PathLike]:
    """Return Python package paths uploaded with every PythonOP.

    ``dptbflow`` is always included because the OP classes live in this
    repository. ``dflow``/``jsonpickle`` are normally added by
    PythonOPTemplate(upload_dflow=True), but including ``dflow`` here keeps the
    behavior explicit and resilient to template_config overrides. ``dpdata`` is
    needed by AIMD input preparation when remote images only contain ABACUS,
    and ``dpgen`` is needed by both AIMD ABACUS input generation and DPGEN
    stages when the execution image does not provide it.
    """
    names = ["dptbflow", "dflow", "jsonpickle", "dpdata", "dpgen", "ase"]
    names.extend(package_names or [])
    packages = _python_package_paths(names)
    if extra:
        packages.extend(extra)

    deduped: List[os.PathLike] = []
    seen = set()
    for package in packages:
        path = Path(package).resolve()
        if path in seen:
            continue
        seen.add(path)
        deduped.append(path)
    return deduped


def upload_packages(
    extra: Optional[List[str]] = None,
    package_names: Optional[Iterable[str]] = None,
) -> List[os.PathLike]:
    return upload_python_package(extra, package_names)


def make_python_step(
    name: str,
    op: OP,
    step_config: Dict,
    parameters: Dict,
    artifacts: Dict,
    key: Optional[str] = None,
    upload_python_packages: Optional[List[os.PathLike]] = None,
) -> Step:
    patch_symlink_copy_fallback()
    step_config = deepcopy(step_config)
    template_config = step_config.pop("template_config")
    step_config.pop("template_slice_config", None)
    executor = init_executor(step_config.pop("executor"))
    # Remove non-Step fields
    step_config.pop("command", None)
    # continue_on_success_ratio requires with_param/with_sequence; skip if not applicable
    step_config.pop("continue_on_success_ratio", None)
    return Step(
        name,
        template=PythonOPTemplate(
            op,
            python_packages=upload_python_packages,
            **template_config,
        ),
        parameters=parameters,
        artifacts={key: value for key, value in artifacts.items() if value is not None},
        key=key or name,
        executor=executor,
        **step_config,
    )
