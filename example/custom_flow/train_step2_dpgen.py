import json

import dptbflow
from dflow import Workflow
from dptbflow.flow.train import make_aimd_step, make_dpgen_step


with open("../api/train.json", "r", encoding="utf-8") as fp:
    config = dptbflow.normalize(json.load(fp))

dptbflow.configure_bohrium_runtime(config)
workflow = Workflow(name="dptbflow-train-step2-dpgen")
aimd = make_aimd_step(config)
workflow.add(aimd)
dpgen = make_dpgen_step(config, aimd.outputs.artifacts["aimd_data"], round_index=1)
workflow.add(dpgen)
workflow.submit()
dptbflow.print_argo_url(workflow)
