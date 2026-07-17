import json

import dptbflow
from dptbflow.flowgen import FlowGen


with open("postprocess.json", "r", encoding="utf-8") as fp:
    config = json.load(fp)

config = dptbflow.normalize(config)
workflow = FlowGen(config, debug=False)
workflow.submit()
