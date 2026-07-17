import json

import dptbflow
from dflow import Workflow
from dptbflow.flow.train import make_aimd_step


with open("../api/train.json", "r", encoding="utf-8") as fp:
    config = dptbflow.normalize(json.load(fp))

dptbflow.configure_bohrium_runtime(config)
workflow = Workflow(name="dptbflow-train-step1-aimd")
workflow.add(make_aimd_step(config))
workflow.submit()
dptbflow.print_argo_url(workflow)
