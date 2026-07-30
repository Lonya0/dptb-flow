from copy import deepcopy
import json
from pathlib import Path
from typing import Any, Dict

from dptbflow.op.train.dpgen import DPGEN_STAGE_ORDER


STEP_CONFIG_KEYS = [
    "aimd_config",
    "run_train_config",
    "run_explore_config",
    "run_fp_config",
    "fp_dftio_config",
    "deeptb_train_config",
    "run_dptb_config",
    "relax_config",
    "abacus_config",
    "deeptb_config",
]


def default_step_config() -> Dict[str, Any]:
    return {
        "template_config": {"image": None},
        "template_slice_config": {},
        "executor": None,
        "continue_on_failed": False,
        "parallelism": None,
    }


def _strip_comments(data):
    """Recursively remove all '_comment' and 'comment' keys from dicts."""
    if isinstance(data, dict):
        return {k: _strip_comments(v) for k, v in data.items() if k not in ("_comment", "comment")}
    if isinstance(data, list):
        return [_strip_comments(v) for v in data]
    return data


def _merge_defaults(data: Dict[str, Any], defaults: Dict[str, Any]) -> Dict[str, Any]:
    merged = deepcopy(defaults)
    for key, value in (data or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_defaults(value, merged[key])
        else:
            merged[key] = value
    return merged


def _load_json_if_present(path):
    if path is None:
        return None
    path = Path(path)
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def normalize(config: Dict[str, Any]) -> Dict[str, Any]:
    config = _strip_comments(deepcopy(config))
    config.setdefault("name", "dptbflow")
    config.setdefault("task", {})
    config["task"].setdefault("type", "postprocess")
    if config["task"]["type"] not in {"train", "postprocess"}:
        raise ValueError("task.type must be 'train' or 'postprocess'")
    config.setdefault("upload_python_packages", [])
    config.setdefault("upload_python_package_names", None)

    config["default_step_config"] = _merge_defaults(
        config.get("default_step_config", {}),
        default_step_config(),
    )
    config.setdefault("step_configs", {})
    provided_step_configs = deepcopy(config["step_configs"])
    if "abacus_config" not in config["step_configs"] and "overlap_abacus_config" in config["step_configs"]:
        config["step_configs"]["abacus_config"] = deepcopy(
            config["step_configs"]["overlap_abacus_config"]
        )
    if "deeptb_config" not in config["step_configs"]:
        for legacy_key in ("deeptb_predict_config", "overlap_dftio_config", "dptb_config"):
            if legacy_key in config["step_configs"]:
                config["step_configs"]["deeptb_config"] = deepcopy(
                    config["step_configs"][legacy_key]
                )
                break
    for key in STEP_CONFIG_KEYS:
        config["step_configs"][key] = _merge_defaults(
            config["step_configs"].get(key, {}),
            config["default_step_config"],
        )
    if "aimd_config" not in provided_step_configs and "run_fp_config" in provided_step_configs:
        config["step_configs"]["aimd_config"] = deepcopy(config["step_configs"]["run_fp_config"])

    config.setdefault("inputs", {})
    config["inputs"].setdefault("init_confs_uri", None)
    config["inputs"].setdefault("init_confs_prefix", ".")
    config["inputs"].setdefault("init_confs_paths", [])
    config["inputs"].setdefault("pp_orb_uri", None)
    config["inputs"].setdefault("pp_orb_paths", [])
    legacy_type_map = (
        config.get("postprocess", {}).get("relax", {}).get("type_map")
        or config.get("postprocess", {}).get("overlap", {}).get("type_map")
        or config.get("train", {}).get("dpgen", {}).get("param", {}).get("type_map")
        or []
    )
    config["inputs"].setdefault("type_map", legacy_type_map)
    config["inputs"].setdefault("deepmd_model_uri", None)
    config["inputs"].setdefault("deepmd_model_path", None)
    config["inputs"].setdefault("deeptb_model_uri", None)
    config["inputs"].setdefault("deeptb_model_path", None)
    config["inputs"].setdefault("dptb_train_input_uri", None)
    config["inputs"].setdefault("dptb_train_input_path", None)

    config.setdefault("train", {})
    config["train"].setdefault("rounds", 1)
    config["train"].setdefault("skip_aimd", False)
    config["train"].setdefault("aimd", {})
    config["train"].setdefault("dpgen", {})
    config["train"].setdefault("fp_dftio", {})
    config["train"].setdefault("deeptb_train", {})

    config["train"]["aimd"].setdefault("command", "abacus | tee log.abacus")
    config["train"]["aimd"].setdefault("output_patterns", ["."])
    config["train"]["aimd"].setdefault("version_commands", {"abacus": "abacus --version"})
    config["train"]["dpgen"].setdefault("param", {})
    config["train"]["dpgen"].setdefault("param_file", None)
    if not config["train"]["dpgen"]["param"] and config["train"]["dpgen"]["param_file"]:
        loaded_param = _load_json_if_present(config["train"]["dpgen"]["param_file"])
        if loaded_param is not None:
            config["train"]["dpgen"]["param"] = loaded_param
    config["train"]["dpgen"]["param"]["type_map"] = list(config["inputs"]["type_map"])
    config["train"]["dpgen"].setdefault("stages", DPGEN_STAGE_ORDER)
    config["train"]["dpgen"].setdefault("seed_data_dir", "data.init")
    config["train"]["dpgen"].setdefault("sampled_data_patterns", ["iter.*/02.fp/data.*", "."])
    config["train"]["dpgen"].setdefault("version_commands", {"dpgen": "dpgen --version"})
    config["train"]["fp_dftio"].setdefault("fp_command", None)
    config["train"]["fp_dftio"].setdefault("dftio_command", None)
    config["train"]["fp_dftio"].setdefault("dftio_parse_args", {})
    config["train"]["fp_dftio"].setdefault("output_patterns", ["."])
    config["train"]["fp_dftio"].setdefault(
        "version_commands",
        {
            "abacus": "abacus --version",
            "dftio": "python -c \"import dftio; print(getattr(dftio, '__version__', 'unknown'))\"",
        },
    )
    config["train"]["deeptb_train"].setdefault("command", None)
    config["train"]["deeptb_train"].setdefault("input_file", "dptb-train.json")
    config["train"]["deeptb_train"].setdefault("output_patterns", ["."])
    config["train"]["deeptb_train"].setdefault("version_commands", {"deeptb": "dptb --version"})

    config.setdefault("postprocess", {})
    config["postprocess"].setdefault("relax", {"type": "pass"})
    config["postprocess"].setdefault("auto_override_overlap", False)
    config["postprocess"].setdefault("overlap", {})
    config["postprocess"].setdefault("predict", {})
    config["postprocess"]["relax"].setdefault("type", "pass")
    config["postprocess"]["relax"].setdefault("command", None)
    config["postprocess"]["relax"].setdefault("use_dispatcher", False)
    config["postprocess"]["relax"].setdefault("ensemble", "min")
    config["postprocess"]["relax"].setdefault("nsteps", 1000)
    config["postprocess"]["relax"].setdefault("temp", 300)
    config["postprocess"]["relax"].setdefault("press", 0.0)
    config["postprocess"]["relax"].setdefault("dt", 0.001)
    config["postprocess"]["relax"].setdefault("fixed_atom_ids", [])
    config["postprocess"]["relax"].setdefault("fixed_atom_indices", [])
    config["postprocess"]["relax"].setdefault("fixed_z_ranges", [])
    config["postprocess"]["relax"].setdefault("output_patterns", ["relaxed.vasp", "*.vasp", "POSCAR*"])
    config["postprocess"]["relax"].setdefault(
        "version_commands",
        {"lammps": "lmp -h | head -n 1", "deepmd": "dp --version"},
    )
    config["postprocess"]["overlap"].setdefault("command", "abacus")
    config["postprocess"]["overlap"].setdefault(
        "input_uri", config["inputs"].get("overlap_input_uri")
    )
    config["postprocess"]["overlap"].setdefault(
        "input_path", config["inputs"].get("overlap_input_path")
    )
    config["postprocess"]["overlap"].setdefault("input_params", {})
    config["postprocess"]["overlap"].setdefault("structure_format", "vasp/poscar")
    config["postprocess"]["overlap"].setdefault(
        "version_commands",
        {"abacus": "abacus --version"},
    )
    config["postprocess"]["overlap"].setdefault(
        "dftio_version_commands",
        {"dftio": "python -c \"import dftio; print(getattr(dftio, '__version__', 'unknown'))\""},
    )
    config["postprocess"]["predict"].setdefault("targets", ["hamiltonian"])
    config["postprocess"]["predict"].setdefault("command", None)
    config["postprocess"]["predict"].setdefault("use_dispatcher", False)
    config["postprocess"]["predict"].setdefault("options", {})
    config["postprocess"]["predict"].setdefault("output_patterns", ["results", "results.json", "summary.json", "*.log"])
    config["postprocess"]["predict"].setdefault(
        "version_commands",
        {"deeptb": "python -c \"import importlib.metadata as m; print(m.version('dptb'))\""},
    )

    return config
