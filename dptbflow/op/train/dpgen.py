from pathlib import Path

from dflow.python import Artifact, BigParameter, OP, OPIO, OPIOSign
import shutil

from dptbflow.utils.fs import pack_paths, unpack_archive
from dptbflow.utils.logging import print_banner, probe_versions, write_json_log


DPGEN_STAGE_ORDER = [
    "make_train",
    "run_train",
    "post_train",
    "make_model_devi",
    "run_model_devi",
    "post_model_devi",
    "make_fp",
    "run_fp",
    "post_fp",
]


def _load_mapping(config, file_key, value_key, default=None):
    if config.get(value_key) is not None:
        return config[value_key]
    if config.get(file_key) is not None:
        raise ValueError(
            f"{file_key} must be resolved before submitting the workflow; "
            "pass the loaded mapping via dflow parameter instead"
        )
    return {} if default is None else default


def _prepare_dpgen_inputs(config, dpgen_mdata):
    from dpgen.generator import run as dpgen_run
    from dpgen.remote.decide_machine import convert_mdata
    from dpgen.util import normalize, setup_ele_temp

    jdata = _load_mapping(config, "param_file", "param")

    jdata = normalize(dpgen_run.run_jdata_arginfo(), jdata, strict_check=False)
    dpgen_run.update_mass_map(jdata)

    use_ele_temp = jdata.get("use_ele_temp", 0)
    if use_ele_temp == 1:
        setup_ele_temp(False)
    elif use_ele_temp == 2:
        setup_ele_temp(True)

    return jdata, convert_mdata(dpgen_mdata)


def _call_dpgen_stage(stage, iter_index, jdata, mdata):
    from dpgen.generator import run as dpgen_run
    from dpgen.generator.lib.utils import log_iter

    stage_map = {
        "make_train": lambda: dpgen_run.make_train(iter_index, jdata, mdata),
        "run_train": lambda: dpgen_run.run_train(iter_index, jdata, mdata),
        "post_train": lambda: dpgen_run.post_train(iter_index, jdata, mdata),
        "make_model_devi": lambda: dpgen_run.make_model_devi(iter_index, jdata, mdata),
        "run_model_devi": lambda: dpgen_run.run_model_devi(iter_index, jdata, mdata),
        "post_model_devi": lambda: dpgen_run.post_model_devi(iter_index, jdata, mdata),
        "make_fp": lambda: dpgen_run.make_fp(iter_index, jdata, mdata),
        "run_fp": lambda: dpgen_run.run_fp(iter_index, jdata, mdata),
        "post_fp": lambda: dpgen_run.post_fp(iter_index, jdata),
    }
    if stage not in stage_map:
        raise ValueError(f"unknown DPGEN stage: {stage}")
    log_iter(stage, iter_index, DPGEN_STAGE_ORDER.index(stage))
    return stage_map[stage]()


class RunDPGENStage(OP):
    @classmethod
    def get_input_sign(cls):
        return OPIOSign(
            {
                "workspace": Artifact(Path, optional=True),
                "seed_data": Artifact(Path, optional=True),
                "dpgen_config": BigParameter(dict),
                "dpgen_mdata": BigParameter(dict),
                "round_index": BigParameter(int),
                "stage": BigParameter(str),
            }
        )

    @classmethod
    def get_output_sign(cls):
        return OPIOSign(
            {
                "workspace": Artifact(Path),
                "log": Artifact(Path),
                "summary": BigParameter(dict),
                "continue_active_learning": BigParameter(bool),
            }
        )

    @OP.exec_sign_check
    def execute(self, op_in: OPIO) -> OPIO:
        stage = op_in["stage"]
        round_index = op_in["round_index"]
        config = op_in["dpgen_config"]
        dpgen_mdata = op_in["dpgen_mdata"]
        print_banner(f"dptbflow train step 2: DPGEN {stage} round {round_index}")

        workspace = Path("dpgen_workspace")
        workspace.mkdir(exist_ok=True)
        if op_in.get("workspace"):
            if workspace.exists():
                shutil.rmtree(workspace)
            unpack_archive(op_in["workspace"], Path("."))
        if op_in.get("seed_data") and not (workspace / config.get("seed_data_dir", "data.init")).exists():
            unpack_archive(op_in["seed_data"], workspace / config.get("seed_data_dir", "data.init"))

        versions = probe_versions(config.get("version_commands"), workspace / f"{stage}_versions.log")
        jdata, mdata = _prepare_dpgen_inputs(config, dpgen_mdata)

        cwd = Path.cwd()
        try:
            import os

            os.chdir(workspace)
            result = _call_dpgen_stage(stage, round_index - 1, jdata, mdata)
        finally:
            import os

            os.chdir(cwd)

        cont = True if result is None else bool(result)
        summary = {
            "step": "dpgen_stage",
            "stage": stage,
            "round_index": round_index,
            "dpgen_iter_index": round_index - 1,
            "continue_active_learning": cont,
            "versions": versions,
            "workspace": str(workspace.absolute()),
        }
        summary_path = workspace / f"{stage}_summary.json"
        write_json_log(summary_path, summary)
        archive = pack_paths([workspace], f"dpgen_workspace_{stage}.tar.gz")
        return OPIO(
            {
                "workspace": archive,
                "log": summary_path.absolute(),
                "summary": summary,
                "continue_active_learning": cont,
            }
        )


class CollectDPGENData(OP):
    @classmethod
    def get_input_sign(cls):
        return OPIOSign(
            {
                "workspace": Artifact(Path),
                "dpgen_config": BigParameter(dict),
                "round_index": BigParameter(int),
            }
        )

    @classmethod
    def get_output_sign(cls):
        return OPIOSign(
            {
                "sampled_data": Artifact(Path),
                "log": Artifact(Path),
                "summary": BigParameter(dict),
            }
        )

    @OP.exec_sign_check
    def execute(self, op_in: OPIO) -> OPIO:
        round_index = op_in["round_index"]
        config = op_in["dpgen_config"]
        print_banner(f"dptbflow train step 2: collect DPGEN data round {round_index}")
        unpack_archive(op_in["workspace"], Path("."))
        workspace = Path("dpgen_workspace")
        patterns = config.get(
            "sampled_data_patterns",
            [
                f"iter.{round_index - 1:06d}/02.fp/data.*",
                "iter.*/02.fp/data.*",
                ".",
            ],
        )
        outputs = []
        for pattern in patterns:
            if pattern in (".", "", "./"):
                outputs.append(workspace)
            else:
                outputs.extend(workspace.glob(pattern))
        if not outputs:
            outputs = [workspace]

        archive = pack_paths(outputs, "sampled_data.tar.gz")
        summary = {
            "step": "dpgen_collect",
            "round_index": round_index,
            "patterns": patterns,
            "n_outputs": len(outputs),
            "outputs": [str(path) for path in outputs],
        }
        summary_path = workspace / "collect_summary.json"
        write_json_log(summary_path, summary)
        return OPIO({"sampled_data": archive, "log": summary_path.absolute(), "summary": summary})
