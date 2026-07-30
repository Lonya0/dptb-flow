import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, Iterable, Optional, Union

import dflow
from dflow import Workflow
from dflow.argo_objects import get_pod_name

from dptbflow.args import normalize
from dptbflow.flow import make_postprocess_step, make_train_step
from dptbflow.utils.argo import configure_bohrium_runtime, print_argo_url
from dptbflow.utils.logging import print_banner


class FlowGen:
    def __init__(
        self,
        config: Dict,
        debug: bool = False,
        detach: bool = False,
        download_path: Union[Path, str] = Path("../"),
    ):
        self._configure_output_buffering()
        self._download_path = Path(download_path)
        dflow.config["detach"] = detach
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
        self._print_runtime_summary()
        self.workflow = Workflow(name=self._config["name"])
        if self._wf_type == "train":
            self.workflow.add(make_train_step(self._config))
        elif self._wf_type == "postprocess":
            self.workflow.add(make_postprocess_step(self._config))
        else:
            raise RuntimeError(f"unknown workflow type: {self._wf_type}")

    @staticmethod
    def _configure_output_buffering():
        for stream in (sys.stdout, sys.stderr):
            reconfigure = getattr(stream, "reconfigure", None)
            if callable(reconfigure):
                try:
                    reconfigure(line_buffering=True)
                except Exception:
                    pass

    @property
    def wf_type(self):
        return self._wf_type

    @property
    def download_path(self):
        return self._download_path

    @property
    def config(self):
        return self._config

    def submit(self, watch: bool = None, interval: int = 10):
        submitted_workflow = self.workflow.submit()
        print_argo_url(self.workflow, fallback_workflow=submitted_workflow)
        if watch is None:
            watch = not dflow.config.get("detach", False)
        if watch and dflow.config["mode"] != "debug":
            self._watch_steps(interval=interval)
        if dflow.config["mode"] == "debug":
            status_file = Path(dflow.config["debug_workdir"]) / self.workflow.id / "status"
            if status_file.exists():
                status = status_file.read_text(encoding="utf-8").strip()
                if status not in {"Succeeded", "Pending", "Running"}:
                    try:
                        steps = self.workflow.query_step(sort_by_generation=True)
                    except Exception:
                        steps = []
                    self._print_failure_diagnostics(steps)
                    raise RuntimeError(f"Workflow {self.workflow.id} failed in debug mode: {status}")
        return self.workflow

    def _watch_steps(self, interval: int = 10):
        seen = {}
        print_banner(f"dptbflow {self._wf_type} workflow monitor")
        print(f"[dptbflow] workflow id: {self.workflow.id}")
        while True:
            status = self.workflow.query_status()
            try:
                steps = self.workflow.query_step(sort_by_generation=True)
            except Exception as exc:
                print(f"[dptbflow] workflow status: {status}; step query failed: {exc}")
                steps = []
            for step in steps:
                step_identity = getattr(step, "id", None) or self._step_label(step)
                key = self._step_label(step)
                phase = step.phase
                if seen.get(step_identity) != phase:
                    seen[step_identity] = phase
                    message = self._step_message(step)
                    line = f"[dptbflow] step {key}: {phase}"
                    if message and phase in {"Failed", "Error"}:
                        line += f" - {message}"
                    print(line)
            if status not in {"Pending", "Running"}:
                print(f"[dptbflow] workflow status: {status}")
                if status not in {"Succeeded"}:
                    self._print_failure_diagnostics(steps)
                    raise RuntimeError(
                        f"Workflow {self.workflow.id} failed: {status}. "
                        "See dptbflow failure diagnostics above."
                    )
                return
            time.sleep(interval)

    def _print_runtime_summary(self):
        step_configs = self._config.get("step_configs", {})
        if self._wf_type == "postprocess":
            self._print_step_config("postprocess relax", step_configs.get("relax_config"))
            if self._config.get("postprocess", {}).get("auto_override_overlap", False):
                self._print_step_config(
                    "postprocess ABACUS overlap", step_configs.get("abacus_config")
                )
                self._print_step_config(
                    "postprocess dftio overlap", step_configs.get("deeptb_config")
                )
            self._print_step_config("postprocess predict", step_configs.get("deeptb_config"))
            relax_use_dispatcher = (
                self._config.get("postprocess", {}).get("relax", {}).get("use_dispatcher", False)
            )
            relax_mode = "nested dpdispatcher" if relax_use_dispatcher else "remote PythonOP step"
            print(f"[dptbflow] postprocess relax execution: {relax_mode}")
            use_dispatcher = (
                self._config.get("postprocess", {}).get("predict", {}).get("use_dispatcher", False)
            )
            mode = "nested dpdispatcher" if use_dispatcher else "remote PythonOP step"
            print(f"[dptbflow] postprocess predict execution: {mode}")
        elif self._wf_type == "train":
            for label, key in (
                ("train DP", "run_train_config"),
                ("train DeePTB", "run_dptb_config"),
                ("train explore", "run_explore_config"),
                ("train FP", "run_fp_config"),
            ):
                self._print_step_config(label, step_configs.get(key))

    def _print_step_config(self, label: str, step_config: Optional[Dict]):
        if not step_config:
            print(f"[dptbflow] {label} step_config: missing")
            return
        image = step_config.get("template_config", {}).get("image", "<default>")
        executor = step_config.get("executor") or {}
        executor_type = executor.get("type", "local")
        machine = executor.get("machine_dict", {}) if isinstance(executor, dict) else {}
        context_type = machine.get("context_type", "-")
        input_data = machine.get("remote_profile", {}).get("input_data", {})
        scass_type = input_data.get("scass_type", "-")
        command = step_config.get("command")
        suffix = f", command={command}" if command else ""
        print(
            f"[dptbflow] {label} step_config: image={image}, "
            f"executor={executor_type}, context={context_type}, scass={scass_type}{suffix}"
        )

    def _step_label(self, step) -> str:
        if getattr(step, "key", None):
            return step.key
        display_name = getattr(step, "displayName", None) or getattr(step, "name", None)
        step_id = getattr(step, "id", None)
        if display_name and display_name not in {"[0]", "[1]", "[2]", "[3]"}:
            return display_name
        if display_name and step_id:
            return f"{display_name} ({step_id})"
        return display_name or step_id or "<unknown>"

    def _step_message(self, step) -> str:
        return str(getattr(step, "message", "") or "").strip()

    def _print_failure_diagnostics(self, steps: Iterable):
        failed_steps = [
            step for step in steps
            if getattr(step, "phase", None) in {"Failed", "Error"}
        ]
        if not failed_steps:
            try:
                failed_steps = self.workflow.query_step(phase=["Failed", "Error"], sort_by_generation=True)
            except Exception as exc:
                print(f"[dptbflow] failed-step query unavailable: {exc}")
                failed_steps = []

        print_banner(f"dptbflow {self._wf_type} failure diagnostics")
        print_argo_url(self.workflow)
        if not failed_steps:
            print("[dptbflow] no failed Argo nodes were returned by the workflow query.")
            return

        for step in failed_steps:
            label = self._step_label(step)
            step_type = getattr(step, "type", "-")
            step_id = getattr(step, "id", "-")
            print(f"[dptbflow] failed step: {label}")
            print(f"[dptbflow]   id: {step_id}")
            print(f"[dptbflow]   type: {step_type}")
            message = self._step_message(step)
            if message:
                print(f"[dptbflow]   message: {message}")
            pod_name = self._pod_name(step)
            if pod_name:
                print(f"[dptbflow]   pod: {pod_name}")
            log_text = self._read_step_log(step, pod_name=pod_name)
            if log_text:
                print(f"[dptbflow]   log tail for {label}:")
                print(self._tail_text(log_text, max_lines=160).rstrip())
            elif getattr(step, "type", None) == "Pod":
                print(f"[dptbflow]   pod log unavailable for {label}")

    def _pod_name(self, step) -> Optional[str]:
        if getattr(step, "type", None) != "Pod":
            return None
        try:
            return get_pod_name(
                self.workflow.id,
                getattr(step, "name"),
                getattr(step, "templateName"),
                getattr(step, "id"),
            )
        except Exception:
            return None

    def _read_step_log(self, step, pod_name: Optional[str] = None) -> Optional[str]:
        if dflow.config["mode"] == "debug":
            key = getattr(step, "key", None) or getattr(step, "id", None)
            if not key:
                return None
            log_path = Path(dflow.config["debug_workdir"]) / self.workflow.id / key / "log.txt"
            if log_path.exists():
                return log_path.read_text(encoding="utf-8", errors="replace")
            return None
        if getattr(step, "type", None) != "Pod":
            return None
        pod_name = pod_name or self._pod_name(step)
        if not pod_name:
            return None
        try:
            return self.workflow.get_k8s_core_v1_api().read_namespaced_pod_log(
                name=pod_name,
                namespace=self.workflow.namespace,
                container="main",
                tail_lines=200,
            )
        except Exception as k8s_exc:
            argo_log = self._read_argo_pod_log(pod_name, tail_lines=200)
            if argo_log:
                return argo_log
            return f"[dptbflow] unable to read pod log for {pod_name}: {k8s_exc}"

    def _read_argo_pod_log(self, pod_name: str, tail_lines: int = 200) -> Optional[str]:
        try:
            response = self.workflow.api_instance.api_client.call_api(
                f"/api/v1/workflows/{self.workflow.namespace}/{self.workflow.id}/log",
                "GET",
                response_type=object,
                _return_http_data_only=True,
                header_params=dflow.config["http_headers"],
                query_params=[
                    ("podName", pod_name),
                    ("logOptions.container", "main"),
                    ("logOptions.tailLines", str(tail_lines)),
                ],
            )
        except Exception:
            return None
        return self._parse_argo_log_response(response)

    @staticmethod
    def _parse_argo_log_response(response) -> Optional[str]:
        if response is None:
            return None
        if not isinstance(response, str):
            response = str(response)
        lines = []
        for raw_line in response.splitlines():
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                payload = json.loads(raw_line)
                content = payload.get("result", {}).get("content")
            except Exception:
                content = raw_line
            if content:
                lines.append(str(content))
        return "\n".join(lines) if lines else None

    @staticmethod
    def _tail_text(text: str, max_lines: int = 160) -> str:
        lines = text.splitlines()
        if len(lines) <= max_lines:
            return text
        omitted = len(lines) - max_lines
        return f"... ({omitted} earlier lines omitted) ...\n" + "\n".join(lines[-max_lines:]) + "\n"
