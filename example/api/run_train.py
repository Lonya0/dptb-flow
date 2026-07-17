import json
import os

import dflow
import dptbflow
from dptbflow.flowgen import FlowGen


os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

with open("train.json", "r", encoding="utf-8") as fp:
    config = json.load(fp)

config = dptbflow.normalize(config)
workflow = FlowGen(config, debug=False)
dflow.config["detach"] = False
workflow.submit()
