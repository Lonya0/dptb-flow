from copy import deepcopy
import json
from pathlib import Path

from dflow import InputArtifact, InputParameter, Inputs, OutputArtifact, OutputParameter, Outputs, Step, Steps

from dptbflow.flow.common import build_dispatcher_config, input_confs_artifact, make_python_step, optional_file_artifact, pp_orb_artifact, upload_packages
from dptbflow.utils.artifact import upload_artifact_and_print_uri
from dptbflow.op.train import CollectDPGENData, DPGEN_STAGE_ORDER, RunAIMD, RunDftio, RunDPGENStage, RunDeePTBTrain, RunFP


def _upload_packages_from_config(config):
    return upload_packages(
        config.get("upload_python_packages"),
        config.get("upload_python_package_names"),
    )


def _inject_bohrium_credentials(config):
    """Inject Bohrium credentials from bohrium_config into dflow's bohrium config.
    
    dflow's DispatcherExecutor reads credentials from dflow.plugins.bohrium.config:
    - bohrium.config["username"] -> used as email
    - bohrium.config["password"]
    - bohrium.config["project_id"] -> converted to int as program_id
    
    Do NOT inject into remote_profile directly; let dflow handle it.
    """
    bohrium_config = config.get("bohrium_config")
    if not bohrium_config:
        return
    
    # Populate dflow.plugins.bohrium.config so DispatcherExecutor won't prompt
    try:
        from dflow.plugins import bohrium
        if bohrium_config.get("username"):
            bohrium.config["username"] = bohrium_config["username"]
        if bohrium_config.get("password"):
            bohrium.config["password"] = bohrium_config["password"]
        if bohrium_config.get("project_id"):
            bohrium.config["project_id"] = str(bohrium_config["project_id"])
    except ImportError:
        pass


def _build_dpgen_mdata(config):
    """Build DPGEN's internal machine config (mdata) from step_configs.

    Each DPGEN stage type (train, model_devi, fp) gets its machine dict,
    resources, and command from the corresponding step_config.  Bohrium
    credentials from bohrium_config are injected so dpdispatcher can
    authenticate.  The resulting mdata uses the nested format that
    convert_mdata() flattens.
    """
    bohrium_config = config.get("bohrium_config", {})
    step_configs = config.get("step_configs", {})

    # Map DPGEN stage types to step config keys
    stage_type_map = {
        "train": {
            "config_key": "run_train_config",
            "default_command": "dp",
        },
        "model_devi": {
            "config_key": "run_explore_config",
            "default_command": "lmp",
        },
        "fp": {
            "config_key": "run_fp_config",
            "default_command": "abacus",
        },
    }

    mdata = {}

    for stage_type, info in stage_type_map.items():
        step_config = step_configs.get(info["config_key"], {})
        executor = step_config.get("executor")
        if not executor or executor.get("type") != "dispatcher":
            continue

        machine_dict = deepcopy(executor.get("machine_dict", {}))
        slice_config = step_config.get("template_slice_config", {})

        # Build resources from slice_config or defaults
        resources = {}
        resources["number_node"] = 1
        resources["cpu_per_node"] = 1
        resources["gpu_per_node"] = 0
        if "group_size" in slice_config:
            resources["group_size"] = slice_config["group_size"]
        resources.setdefault("group_size", 1)

        # Inject Bohrium credentials into machine remote_profile
        # dpdispatcher's BohriumContext requires email/password/program_id
        # directly in remote_profile (input_data is only for job config).
        if (
            bohrium_config
            and machine_dict.get("context_type") == "Bohrium"
        ):
            remote_profile = machine_dict.setdefault("remote_profile", {})
            input_data = remote_profile.setdefault("input_data", {})
            if "email" not in remote_profile and bohrium_config.get("username"):
                remote_profile["email"] = bohrium_config["username"]
            if "password" not in remote_profile and bohrium_config.get("password"):
                remote_profile["password"] = bohrium_config["password"]
            if "program_id" not in remote_profile and bohrium_config.get("project_id"):
                remote_profile["program_id"] = int(bohrium_config["project_id"])
            # DPGEN's native dpdispatcher path needs the container image in
            # input_data["image_name"]; dflow's DispatcherExecutor injects it
            # automatically, but DPGEN's make_submission does not.
            image = step_config.get("template_config", {}).get("image")
            if image and not input_data.get("image_name"):
                input_data["image_name"] = image

        # Command from step_config or default
        command = step_config.get("command", info["default_command"])

        mdata[stage_type] = {
            "machine": machine_dict,
            "resources": resources,
            "command": command,
        }

    return mdata


def make_aimd_step(config, init_confs=None, upload_python_packages=None, pp_orb=None):
    init_confs = init_confs or input_confs_artifact(config)
    upload_python_packages = upload_python_packages or _upload_packages_from_config(config)
    artifacts = {"init_confs": init_confs}
    if pp_orb is not None:
        artifacts["pp_orb"] = pp_orb
    dpgen_param = config["train"]["dpgen"].get("param", {})
    return make_python_step(
        "train-aimd",
        RunAIMD,
        config["step_configs"]["run_fp_config"],
        parameters={
            "aimd_config": {
                **config["train"]["aimd"],
                "type_map": dpgen_param.get("type_map", []),
                "fp_pp_files": dpgen_param.get("fp_pp_files", []),
                "fp_orb_files": dpgen_param.get("fp_orb_files", []),
                "user_fp_params": dpgen_param.get("user_fp_params", {}),
            },
            "skip_aimd": config["train"]["skip_aimd"],
            "dispatcher_config": build_dispatcher_config(config, "aimd_config", "abacus"),
        },
        artifacts=artifacts,
        key="train-aimd",
        upload_python_packages=upload_python_packages,
    )


def make_dpgen_step(config, seed_data, round_index=1, upload_python_packages=None):
    upload_python_packages = upload_python_packages or _upload_packages_from_config(config)
    dpgen_mdata = _build_dpgen_mdata(config)
    config = deepcopy(config)
    config["train"]["dpgen"] = _materialize_dpgen_config(config["train"]["dpgen"])
    return Step(
        f"train-dpgen-round-{round_index}",
        template=DPGENRoundSteps(
            f"train-dpgen-round-{round_index}",
            config,
            round_index,
            dpgen_mdata,
            upload_python_packages,
        ),
        artifacts={"seed_data": seed_data},
        key=f"train-dpgen-{round_index}",
    )


def _materialize_dpgen_config(dpgen_config):
    """Resolve local param_file before graph submission.

    Remote OPs should receive dflow parameters/artifacts, not paths that only
    exist on the submitter machine.
    """
    dpgen_config = deepcopy(dpgen_config)
    if not dpgen_config.get("param") and dpgen_config.get("param_file"):
        param_file = Path(dpgen_config["param_file"])
        with param_file.open("r", encoding="utf-8") as fp:
            dpgen_config["param"] = json.load(fp)
    dpgen_config["param_file"] = None
    return dpgen_config


def make_fp_dftio_step(config, sampled_data, upload_python_packages=None):
    _inject_bohrium_credentials(config)
    upload_python_packages = upload_python_packages or _upload_packages_from_config(config)
    return Step(
        "train-fp-dftio",
        template=FPDftioSteps("train-fp-dftio", config, upload_python_packages),
        artifacts={"sampled_data": sampled_data},
        key="train-fp-dftio",
    )


def make_deeptb_train_step(config, training_data, upload_python_packages=None, input_file=None):
    upload_python_packages = upload_python_packages or _upload_packages_from_config(config)
    deeptb_train_config = config["train"]["deeptb_train"]
    # deeptb training runs in the dptb-for-pilot image (run_dptb_config).
    step_config = config["step_configs"]["run_dptb_config"]
    artifacts = {"training_data": training_data}
    if input_file is not None:
        artifacts["input_file"] = input_file
    return make_python_step(
        "train-deeptb",
        RunDeePTBTrain,
        step_config,
        parameters={"deeptb_train_config": deeptb_train_config},
        artifacts=artifacts,
        key="train-deeptb",
        upload_python_packages=upload_python_packages,
    )


def make_train_step(config):
    artifacts = {"init_confs": input_confs_artifact(config)}
    dptb_input = _resolve_dptb_train_input(config)
    if dptb_input is not None:
        artifacts["dptb_train_input"] = dptb_input
    pp_orb = pp_orb_artifact(config)
    if pp_orb is not None:
        artifacts["pp_orb"] = pp_orb
    return Step(
        "train",
        template=TrainSteps("train", config, _upload_packages_from_config(config)),
        artifacts=artifacts,
    )


def _resolve_dptb_train_input(config):
    """Locate the DeePTB training input JSON (dptb-train.json).

    Resolves in order:
    1. inputs.dptb_train_input_uri (uploaded artifact URI)
    2. inputs.dptb_train_input_path (local file path)
    3. train.deeptb_train.input_file (local file path)
    Returns an uploaded artifact or None if no file is provided.
    """
    input_file = optional_file_artifact(
        config, "dptb_train_input_uri", "dptb_train_input_path", "dptb_train_input"
    )
    if input_file is not None:
        return input_file
    deeptb_cfg = config.get("train", {}).get("deeptb_train", {})
    file_path = deeptb_cfg.get("input_file")
    if file_path:
        from pathlib import Path as _Path
        p = _Path(file_path)
        if p.exists():
            return upload_artifact_and_print_uri([str(p)], "dptb_train_input")
    return None


class FPDftioSteps(Steps):
    def __init__(self, name, config, upload_python_packages):
        self._input_parameters = {}
        self._input_artifacts = {
            "sampled_data": InputArtifact(),
        }
        self._output_parameters = {
            "summary": OutputParameter(),
        }
        self._output_artifacts = {
            "training_data": OutputArtifact(),
            "fp_data": OutputArtifact(),
            "logs": OutputArtifact(),
        }
        super().__init__(
            name=name,
            inputs=Inputs(parameters=self._input_parameters, artifacts=self._input_artifacts),
            outputs=Outputs(parameters=self._output_parameters, artifacts=self._output_artifacts),
        )
        self._build(config, upload_python_packages)

    def _build(self, config, upload_python_packages):
        fp_dftio_config = config["train"]["fp_dftio"]
        fp = make_python_step(
            "train-fp",
            RunFP,
            config["step_configs"]["run_fp_config"],
            parameters={"fp_dftio_config": fp_dftio_config},
            artifacts={"sampled_data": self.inputs.artifacts["sampled_data"]},
            key="train-fp",
            upload_python_packages=upload_python_packages,
        )
        self.add(fp)

        dftio = make_python_step(
            "train-dftio",
            RunDftio,
            config["step_configs"]["run_dptb_config"],
            parameters={"fp_dftio_config": fp_dftio_config},
            artifacts={"fp_data": fp.outputs.artifacts["fp_data"]},
            key="train-dftio",
            upload_python_packages=upload_python_packages,
        )
        self.add(dftio)

        self.outputs.artifacts["training_data"]._from = dftio.outputs.artifacts["training_data"]
        self.outputs.artifacts["fp_data"]._from = fp.outputs.artifacts["fp_data"]
        self.outputs.artifacts["logs"]._from = dftio.outputs.artifacts["log"]
        self.outputs.parameters["summary"].value_from_parameter = dftio.outputs.parameters["summary"]


class TrainSteps(Steps):
    def __init__(self, name, config, upload_python_packages):
        self._input_parameters = {}
        self._input_artifacts = {
            "init_confs": InputArtifact(),
            "dptb_train_input": InputArtifact(optional=True),
            "pp_orb": InputArtifact(optional=True),
        }
        self._output_parameters = {
            "summary": OutputParameter(),
        }
        self._output_artifacts = {
            "model": OutputArtifact(),
            "training_data": OutputArtifact(),
            "logs": OutputArtifact(),
        }
        super().__init__(
            name=name,
            inputs=Inputs(parameters=self._input_parameters, artifacts=self._input_artifacts),
            outputs=Outputs(parameters=self._output_parameters, artifacts=self._output_artifacts),
        )
        self._build(config, upload_python_packages)

    def _build(self, config, upload_python_packages):
        # Inject Bohrium credentials into all dispatcher executors early
        # so every step (AIMD, DPGEN, FP, DeePTB) can dispatch to Bohrium.
        _inject_bohrium_credentials(config)

        pp_orb = self.inputs.artifacts.get("pp_orb") if "pp_orb" in self.inputs.artifacts else None
        aimd = make_aimd_step(config, self.inputs.artifacts["init_confs"], upload_python_packages, pp_orb=pp_orb)
        self.add(aimd)

        seed = aimd.outputs.artifacts["aimd_data"]
        dpgen_steps = []
        for round_index in range(1, int(config["train"]["rounds"]) + 1):
            dpgen = make_dpgen_step(config, seed, round_index, upload_python_packages)
            self.add(dpgen)
            dpgen_steps.append(dpgen)
            seed = dpgen.outputs.artifacts["sampled_data"]

        fp_dftio = make_fp_dftio_step(config, seed, upload_python_packages)
        self.add(fp_dftio)
        dptb_input = self.inputs.artifacts["dptb_train_input"] if "dptb_train_input" in self.inputs.artifacts else None
        deeptb_train = make_deeptb_train_step(
            config,
            fp_dftio.outputs.artifacts["training_data"],
            upload_python_packages,
            input_file=dptb_input,
        )
        self.add(deeptb_train)

        self.outputs.artifacts["model"]._from = deeptb_train.outputs.artifacts["model"]
        self.outputs.artifacts["training_data"]._from = fp_dftio.outputs.artifacts["training_data"]
        self.outputs.artifacts["logs"]._from = deeptb_train.outputs.artifacts["log"]
        self.outputs.parameters["summary"].value_from_parameter = deeptb_train.outputs.parameters["summary"]


# Maps each DPGEN stage to the step_config key that provides its compute resources.
DPGEN_STAGE_CONFIG_MAP = {
    "make_train": "run_train_config",
    "run_train": "run_train_config",
    "post_train": "run_train_config",
    "make_model_devi": "run_explore_config",
    "run_model_devi": "run_explore_config",
    "post_model_devi": "run_explore_config",
    "make_fp": "run_fp_config",
    "run_fp": "run_fp_config",
    "post_fp": "run_fp_config",
}


class DPGENRoundSteps(Steps):
    def __init__(self, name, config, round_index, dpgen_mdata, upload_python_packages):
        self._input_parameters = {}
        self._input_artifacts = {"seed_data": InputArtifact()}
        self._output_parameters = {
            "summary": OutputParameter(),
            "continue_active_learning": OutputParameter(),
        }
        self._output_artifacts = {
            "sampled_data": OutputArtifact(),
            "workspace": OutputArtifact(),
            "logs": OutputArtifact(),
        }
        super().__init__(
            name=name,
            inputs=Inputs(parameters=self._input_parameters, artifacts=self._input_artifacts),
            outputs=Outputs(parameters=self._output_parameters, artifacts=self._output_artifacts),
        )
        self._build(config, round_index, dpgen_mdata, upload_python_packages)

    def _build(self, config, round_index, dpgen_mdata, upload_python_packages):
        dpgen_config = deepcopy(config["train"]["dpgen"])
        stages = dpgen_config.get("stages", DPGEN_STAGE_ORDER)
        workspace = None
        last_stage = None

        for stage in stages:
            if stage not in DPGEN_STAGE_ORDER:
                raise ValueError(f"unknown DPGEN stage in train.dpgen.stages: {stage}")

            # Map stage to the step_config that provides its compute resources
            config_key = DPGEN_STAGE_CONFIG_MAP[stage]
            step_config = config["step_configs"][config_key]
            # DPGEN stage OPs run locally so they have access to dflow/dpgen;
            # the actual compute (dp/lmp/abacus) is submitted to Bohrium
            # internally by dpgen's run_submission via dpgen_mdata.
            step_config = {**step_config, "executor": None}

            artifacts = {
                "workspace": workspace,
                "seed_data": self.inputs.artifacts["seed_data"] if workspace is None else None,
            }
            last_stage = make_python_step(
                f"dpgen-{stage.replace('_', '-')}-r{round_index}",
                RunDPGENStage,
                step_config,
                parameters={
                    "dpgen_config": dpgen_config,
                    "dpgen_mdata": dpgen_mdata,
                    "round_index": round_index,
                    "stage": stage,
                },
                artifacts=artifacts,
                key=f"dpgen-{stage.replace('_', '-')}-r{round_index}",
                upload_python_packages=upload_python_packages,
            )
            self.add(last_stage)
            workspace = last_stage.outputs.artifacts["workspace"]

        # Collect step uses run_fp_config (last stage type in the pipeline)
        collect = make_python_step(
            f"dpgen-collect-r{round_index}",
            CollectDPGENData,
            {**config["step_configs"]["run_fp_config"], "executor": None},
            parameters={"dpgen_config": dpgen_config, "round_index": round_index},
            artifacts={"workspace": workspace},
            key=f"dpgen-collect-r{round_index}",
            upload_python_packages=upload_python_packages,
        )
        self.add(collect)
        self.outputs.artifacts["sampled_data"]._from = collect.outputs.artifacts["sampled_data"]
        self.outputs.artifacts["workspace"]._from = workspace
        self.outputs.artifacts["logs"]._from = collect.outputs.artifacts["log"]
        self.outputs.parameters["summary"].value_from_parameter = collect.outputs.parameters["summary"]
        if last_stage is not None:
            self.outputs.parameters["continue_active_learning"].value_from_parameter = last_stage.outputs.parameters[
                "continue_active_learning"
            ]
