import json

import dptbflow
from dflow import Workflow
from dptbflow.flow.train import (
    make_aimd_step,
    make_deeptb_train_step,
    make_dpgen_step,
    make_fp_dftio_step,
)


with open("../api/train.json", "r", encoding="utf-8") as fp:
    config = dptbflow.normalize(json.load(fp))

dptbflow.configure_bohrium_runtime(config)
workflow = Workflow(name="dptbflow-train-step3-dataset-and-train")
aimd = make_aimd_step(config)
workflow.add(aimd)
dpgen = make_dpgen_step(config, aimd.outputs.artifacts["aimd_data"], round_index=1)
workflow.add(dpgen)
fp_dftio = make_fp_dftio_step(config, dpgen.outputs.artifacts["sampled_data"])
workflow.add(fp_dftio)
deeptb_train = make_deeptb_train_step(config, fp_dftio.outputs.artifacts["training_data"])
workflow.add(deeptb_train)
workflow.submit()
dptbflow.print_argo_url(workflow)
