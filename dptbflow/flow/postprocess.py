from dflow import InputArtifact, Inputs, OutputArtifact, OutputParameter, Outputs, Step, Steps

from dptbflow.flow.common import build_dispatcher_config, inject_bohrium_credentials, input_confs_artifact, make_python_step, optional_file_artifact, pp_orb_artifact, upload_packages, upload_python_package
from dptbflow.op.postprocess import ConvertAbacusOverlap, RelaxStructures, RunAbacusOverlap, RunDeePTBPredict
from dptbflow.utils.artifact import get_artifact_from_uri, upload_artifact_and_print_uri


def _upload_packages_from_config(config):
    return upload_packages(
        config.get("upload_python_packages"),
        config.get("upload_python_package_names"),
    )


def _overlap_input_artifact(config):
    overlap_config = config["postprocess"]["overlap"]
    if overlap_config.get("input_uri"):
        return get_artifact_from_uri(overlap_config["input_uri"])
    if overlap_config.get("input_path"):
        return upload_artifact_and_print_uri(overlap_config["input_path"], "overlap_input")
    return None


def make_relax_step(config, init_confs=None, deepmd_model=None, upload_python_packages=None):
    inject_bohrium_credentials(config)
    init_confs = init_confs or input_confs_artifact(config)
    relax_config = {
        **config["postprocess"]["relax"],
        "type_map": list(config["inputs"].get("type_map") or []),
    }
    if deepmd_model is None and str(relax_config.get("type", "pass")).lower() != "pass":
        deepmd_model = optional_file_artifact(config, "deepmd_model_uri", "deepmd_model_path", "deepmd_model")
    upload_python_packages = upload_python_packages or _upload_packages_from_config(config)
    dispatcher_config = {}
    if (
        str(relax_config.get("type", "pass")).lower() != "pass"
        and relax_config.get("use_dispatcher", False)
    ):
        dispatcher_config = build_dispatcher_config(config, "relax_config")
    return make_python_step(
        "postprocess-relax",
        RelaxStructures,
        config["step_configs"]["relax_config"],
        parameters={
            "relax_config": relax_config,
            "dispatcher_config": dispatcher_config,
        },
        artifacts={"init_confs": init_confs, "deepmd_model": deepmd_model},
        key="postprocess-relax",
        upload_python_packages=upload_python_packages,
    )


def make_abacus_overlap_step(
    config,
    relaxed_systems,
    overlap_input=None,
    pp_orb=None,
    upload_python_packages=None,
):
    overlap_input = overlap_input or _overlap_input_artifact(config)
    pp_orb = pp_orb or pp_orb_artifact(config)
    if pp_orb is None:
        raise ValueError(
            "inputs.pp_orb_paths or inputs.pp_orb_uri is required when auto_override_overlap is enabled"
        )
    type_map = list(config["inputs"].get("type_map") or [])
    if not type_map:
        raise ValueError(
            "inputs.type_map is required when auto_override_overlap is enabled"
        )
    overlap_config = {**config["postprocess"]["overlap"], "type_map": type_map}
    upload_python_packages = upload_python_packages or _upload_packages_from_config(config)
    return make_python_step(
        "postprocess-abacus-overlap",
        RunAbacusOverlap,
        config["step_configs"]["abacus_config"],
        parameters={"overlap_config": overlap_config},
        artifacts={
            "relaxed_systems": relaxed_systems,
            "overlap_input": overlap_input,
            "pp_orb": pp_orb,
        },
        key="postprocess-abacus-overlap",
        upload_python_packages=upload_python_packages,
    )


def make_dftio_overlap_step(config, abacus_overlap_data, upload_python_packages=None):
    upload_python_packages = upload_python_packages or _upload_packages_from_config(config)
    return make_python_step(
        "postprocess-dftio-overlap",
        ConvertAbacusOverlap,
        config["step_configs"]["deeptb_config"],
        parameters={
            "overlap_config": {
                **config["postprocess"]["overlap"],
                "type_map": list(config["inputs"].get("type_map") or []),
            }
        },
        artifacts={"abacus_overlap_data": abacus_overlap_data},
        key="postprocess-dftio-overlap",
        upload_python_packages=upload_python_packages,
    )


def make_predict_step(
    config,
    relaxed_systems,
    deeptb_model=None,
    override_overlaps=None,
    upload_python_packages=None,
):
    inject_bohrium_credentials(config)
    if deeptb_model is None:
        deeptb_model = optional_file_artifact(config, "deeptb_model_uri", "deeptb_model_path", "deeptb_model")
    if deeptb_model is None:
        raise ValueError("inputs.deeptb_model_path or inputs.deeptb_model_uri is required for postprocess")
    upload_python_packages = upload_python_package(
        upload_python_packages or _upload_packages_from_config(config),
        package_names=["dptb"],
    )
    return make_python_step(
        "postprocess-predict",
        RunDeePTBPredict,
        config["step_configs"]["deeptb_config"],
        parameters={
            "predict_config": config["postprocess"]["predict"],
            "dispatcher_config": (
                build_dispatcher_config(config, "deeptb_config")
                if config["postprocess"]["predict"].get("use_dispatcher", False)
                else {}
            ),
        },
        artifacts={
            "relaxed_systems": relaxed_systems,
            "deeptb_model": deeptb_model,
            "override_overlaps": override_overlaps,
        },
        key="postprocess-predict",
        upload_python_packages=upload_python_packages,
    )


def make_postprocess_step(config):
    inject_bohrium_credentials(config)
    artifacts = {"init_confs": input_confs_artifact(config)}
    deepmd_model = None
    if str(config["postprocess"]["relax"].get("type", "pass")).lower() != "pass":
        deepmd_model = optional_file_artifact(config, "deepmd_model_uri", "deepmd_model_path", "deepmd_model")
    if deepmd_model is not None:
        artifacts["deepmd_model"] = deepmd_model
    deeptb_model = optional_file_artifact(config, "deeptb_model_uri", "deeptb_model_path", "deeptb_model")
    if deeptb_model is None:
        raise ValueError("inputs.deeptb_model_path or inputs.deeptb_model_uri is required for postprocess")
    artifacts["deeptb_model"] = deeptb_model
    if config["postprocess"].get("auto_override_overlap", False):
        overlap_input = _overlap_input_artifact(config)
        if overlap_input is not None:
            artifacts["overlap_input"] = overlap_input
        pp_orb = pp_orb_artifact(config)
        if pp_orb is None:
            raise ValueError(
                "inputs.pp_orb_paths or inputs.pp_orb_uri is required when auto_override_overlap is enabled"
            )
        artifacts["pp_orb"] = pp_orb
    return Step(
        "postprocess",
        template=PostprocessSteps("postprocess", config, _upload_packages_from_config(config)),
        artifacts=artifacts,
    )


class PostprocessSteps(Steps):
    def __init__(self, name, config, upload_python_packages):
        self._input_parameters = {}
        self._input_artifacts = {
            "init_confs": InputArtifact(),
            "deepmd_model": InputArtifact(optional=True),
            "deeptb_model": InputArtifact(),
            "overlap_input": InputArtifact(optional=True),
            "pp_orb": InputArtifact(optional=True),
        }
        self._output_parameters = {
            "summary": OutputParameter(),
        }
        self._output_artifacts = {
            "relaxed_systems": OutputArtifact(),
            "predict_results": OutputArtifact(),
            "overlaps": OutputArtifact(optional=True),
            "logs": OutputArtifact(),
        }
        super().__init__(
            name=name,
            inputs=Inputs(parameters=self._input_parameters, artifacts=self._input_artifacts),
            outputs=Outputs(parameters=self._output_parameters, artifacts=self._output_artifacts),
        )
        self._build(config, upload_python_packages)

    def _build(self, config, upload_python_packages):
        relax = make_relax_step(
            config,
            init_confs=self.inputs.artifacts["init_confs"],
            deepmd_model=self.inputs.artifacts["deepmd_model"],
            upload_python_packages=upload_python_packages,
        )
        self.add(relax)
        overlaps = None
        if config["postprocess"].get("auto_override_overlap", False):
            abacus_overlap = make_abacus_overlap_step(
                config,
                relaxed_systems=relax.outputs.artifacts["relaxed_systems"],
                overlap_input=self.inputs.artifacts["overlap_input"],
                pp_orb=self.inputs.artifacts["pp_orb"],
                upload_python_packages=upload_python_packages,
            )
            self.add(abacus_overlap)
            dftio_overlap = make_dftio_overlap_step(
                config,
                abacus_overlap.outputs.artifacts["abacus_overlap_data"],
                upload_python_packages=upload_python_packages,
            )
            self.add(dftio_overlap)
            overlaps = dftio_overlap.outputs.artifacts["overlaps"]
            self.outputs.artifacts["overlaps"]._from = overlaps

        predict = make_predict_step(
            config,
            relaxed_systems=relax.outputs.artifacts["relaxed_systems"],
            deeptb_model=self.inputs.artifacts["deeptb_model"],
            override_overlaps=overlaps,
            upload_python_packages=upload_python_packages,
        )
        self.add(predict)
        self.outputs.artifacts["relaxed_systems"]._from = relax.outputs.artifacts["relaxed_systems"]
        self.outputs.artifacts["predict_results"]._from = predict.outputs.artifacts["predict_results"]
        self.outputs.artifacts["logs"]._from = predict.outputs.artifacts["log"]
        self.outputs.parameters["summary"].value_from_parameter = predict.outputs.parameters["summary"]
