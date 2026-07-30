import json

import dptbflow
from dflow import Workflow
from dptbflow.flow.postprocess import (
    make_abacus_overlap_step,
    make_dftio_overlap_step,
    make_predict_step,
    make_relax_step,
)


with open("../api/postprocess.json", "r", encoding="utf-8") as fp:
    config = dptbflow.normalize(json.load(fp))

dptbflow.configure_bohrium_runtime(config)
workflow = Workflow(name="dptbflow-postprocess-step2-predict")
relax = make_relax_step(config)
workflow.add(relax)
overlaps = None
if config["postprocess"].get("auto_override_overlap", False):
    abacus_overlap = make_abacus_overlap_step(config, relax.outputs.artifacts["relaxed_systems"])
    workflow.add(abacus_overlap)
    dftio_overlap = make_dftio_overlap_step(
        config, abacus_overlap.outputs.artifacts["abacus_overlap_data"]
    )
    workflow.add(dftio_overlap)
    overlaps = dftio_overlap.outputs.artifacts["overlaps"]
predict = make_predict_step(
    config,
    relax.outputs.artifacts["relaxed_systems"],
    override_overlaps=overlaps,
)
workflow.add(predict)
workflow.submit()
dptbflow.print_argo_url(workflow)
