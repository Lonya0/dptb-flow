import json

import dptbflow
from dflow import Workflow
from dptbflow.flow.postprocess import make_predict_step, make_relax_step


with open("../api/postprocess.json", "r", encoding="utf-8") as fp:
    config = dptbflow.normalize(json.load(fp))

dptbflow.configure_bohrium_runtime(config)
workflow = Workflow(name="dptbflow-postprocess-step2-predict")
relax = make_relax_step(config)
workflow.add(relax)
predict = make_predict_step(config, relax.outputs.artifacts["relaxed_systems"])
workflow.add(predict)
workflow.submit()
dptbflow.print_argo_url(workflow)
