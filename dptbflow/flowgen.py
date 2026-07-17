import os
from pathlib import Path
from typing import Dict, Union

import dflow
from dflow import Workflow

from dptbflow.args import normalize
from dptbflow.flow import make_postprocess_step, make_train_step
from dptbflow.utils.argo import configure_bohrium_runtime, print_argo_url


class FlowGen:
    def __init__(
        self,
        config: Dict,
        debug: bool = False,
        download_path: Union[Path, str] = Path("../"),
    ):
        self._download_path = Path(download_path)
        if debug:
            os.environ["DFLOW_DEBUG"] = "1"
            os.environ["DFLOW_DEBUG_COPY_METHOD"] = "copy"
            dflow.config["mode"] = "debug"
            dflow.config["debug_copy_method"] = "copy"
        elif os.environ.get("DFLOW_DEBUG"):
            del os.environ["DFLOW_DEBUG"]
            dflow.config["mode"] = "default"

        self._config = normalize(config)
        configure_bohrium_runtime(
            self._config,
            configure_dflow=dflow.config["mode"] != "debug",
        )
        self._wf_type = self._config["task"]["type"]
        print(f"[dptbflow] dflow mode: {dflow.config['mode']}")
        print(f"[dptbflow] workflow type: {self._wf_type}")
        self.workflow = Workflow(name=self._config["name"])
        if self._wf_type == "train":
            self.workflow.add(make_train_step(self._config))
        elif self._wf_type == "postprocess":
            self.workflow.add(make_postprocess_step(self._config))
        else:
            raise RuntimeError(f"unknown workflow type: {self._wf_type}")

    @property
    def wf_type(self):
        return self._wf_type

    @property
    def download_path(self):
        return self._download_path

    @property
    def config(self):
        return self._config

    def submit(self):
        submitted_workflow = self.workflow.submit()
        print_argo_url(self.workflow, fallback_workflow=submitted_workflow)
        if dflow.config["mode"] == "debug":
            status_file = Path(self.workflow.id) / "status"
            if status_file.exists():
                status = status_file.read_text(encoding="utf-8").strip()
                if status not in {"Succeeded", "Pending", "Running"}:
                    raise RuntimeError(f"Workflow {self.workflow.id} failed in debug mode: {status}")
        return self.workflow
