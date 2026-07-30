import argparse
import json
from pathlib import Path

from dptbflow import FlowGen, normalize


def _load_config(path):
    with Path(path).open("r", encoding="utf-8") as fp:
        return json.load(fp)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="dptbflow", description="Run DeePTB train/postprocess workflows with dflow.")
    parser.add_argument("mode", choices=["train", "postprocess"], help="Workflow mode.")
    parser.add_argument("config", help="Path to workflow JSON config.")
    parser.add_argument("--debug", action="store_true", help="Use dflow debug mode.")
    parser.add_argument("--no-submit", action="store_true", help="Build the workflow but do not submit it.")
    args = parser.parse_args(argv)

    config = _load_config(args.config)
    config.setdefault("task", {})
    config["task"]["type"] = args.mode
    config = normalize(config)
    wf = FlowGen(config, debug=args.debug, detach=False)
    if args.no_submit:
        print("[dptbflow] workflow built; submission skipped by --no-submit")
        return 0
    wf.submit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
