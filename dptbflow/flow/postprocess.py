from dflow import InputArtifact, Inputs, OutputArtifact, OutputParameter, Outputs, Step, Steps

from dptbflow.flow.common import build_dispatcher_config, inject_bohrium_credentials, input_confs_artifact, make_python_step, optional_file_artifact, upload_packages
from dptbflow.op.postprocess import RelaxStructures, RunDeePTBPredict


def _upload_packages_from_config(config):
    return upload_packages(
        config.get("upload_python_packages"),
        config.get("upload_python_package_names"),
    )


def make_relax_step(config, init_confs=None, deepmd_model=None, upload_python_packages=None):
    inject_bohrium_credentials(config)
    init_confs = init_confs or input_confs_artifact(config)
    if deepmd_model is None:
        deepmd_model = optional_file_artifact(config, "deepmd_model_uri", "deepmd_model_path", "deepmd_model")
    upload_python_packages = upload_python_packages or _upload_packages_from_config(config)
    return make_python_step(
        "postprocess-relax",
        RelaxStructures,
        config["step_configs"]["relax_config"],
        parameters={
            "relax_config": config["postprocess"]["relax"],
            "dispatcher_config": build_dispatcher_config(config, "relax_config"),
        },
        artifacts={"init_confs": init_confs, "deepmd_model": deepmd_model},
        key="postprocess-relax",
        upload_python_packages=upload_python_packages,
    )


def make_predict_step(config, relaxed_systems, deeptb_model=None, upload_python_packages=None):
    inject_bohrium_credentials(config)
    if deeptb_model is None:
        deeptb_model = optional_file_artifact(config, "deeptb_model_uri", "deeptb_model_path", "deeptb_model")
    if deeptb_model is None:
        raise ValueError("inputs.deeptb_model_path or inputs.deeptb_model_uri is required for postprocess")
    upload_python_packages = upload_python_packages or _upload_packages_from_config(config)
    return make_python_step(
        "postprocess-predict",
        RunDeePTBPredict,
        config["step_configs"]["deeptb_predict_config"],
        parameters={
            "predict_config": config["postprocess"]["predict"],
            "dispatcher_config": build_dispatcher_config(config, "deeptb_predict_config"),
        },
        artifacts={"relaxed_systems": relaxed_systems, "deeptb_model": deeptb_model},
        key="postprocess-predict",
        upload_python_packages=upload_python_packages,
    )


def make_postprocess_step(config):
    inject_bohrium_credentials(config)
    artifacts = {"init_confs": input_confs_artifact(config)}
    deepmd_model = optional_file_artifact(config, "deepmd_model_uri", "deepmd_model_path", "deepmd_model")
    if deepmd_model is not None:
        artifacts["deepmd_model"] = deepmd_model
    deeptb_model = optional_file_artifact(config, "deeptb_model_uri", "deeptb_model_path", "deeptb_model")
    if deeptb_model is None:
        raise ValueError("inputs.deeptb_model_path or inputs.deeptb_model_uri is required for postprocess")
    artifacts["deeptb_model"] = deeptb_model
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
        }
        self._output_parameters = {
            "summary": OutputParameter(),
        }
        self._output_artifacts = {
            "relaxed_systems": OutputArtifact(),
            "predict_results": OutputArtifact(),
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
        predict = make_predict_step(
            config,
            relaxed_systems=relax.outputs.artifacts["relaxed_systems"],
            deeptb_model=self.inputs.artifacts["deeptb_model"],
            upload_python_packages=upload_python_packages,
        )
        self.add(predict)
        self.outputs.artifacts["relaxed_systems"]._from = relax.outputs.artifacts["relaxed_systems"]
        self.outputs.artifacts["predict_results"]._from = predict.outputs.artifacts["predict_results"]
        self.outputs.artifacts["logs"]._from = predict.outputs.artifacts["log"]
        self.outputs.parameters["summary"].value_from_parameter = predict.outputs.parameters["summary"]
