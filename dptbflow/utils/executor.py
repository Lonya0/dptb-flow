from copy import deepcopy

from dflow import config as dflow_config
from dflow.plugins.dispatcher import DispatcherExecutor


def init_executor(executor_dict):
    if executor_dict is None:
        return None
    if dflow_config.get("mode") == "debug":
        return None
    executor_dict = deepcopy(executor_dict)
    etype = executor_dict.pop("type")
    if etype == "dispatcher":
        return DispatcherExecutor(**executor_dict)
    raise RuntimeError(f"unknown executor type: {etype}")
