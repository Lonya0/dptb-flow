from pathlib import Path
import json
import shutil

from dflow.python import Artifact, BigParameter, OP, OPIO, OPIOSign

from dptbflow.utils.fs import collect_outputs, pack_paths, safe_symlink, set_directory, unpack_archive
from dptbflow.utils.logging import print_banner, probe_versions, run_command, write_json_log


class RunDeePTBTrain(OP):
    @classmethod
    def get_input_sign(cls):
        return OPIOSign(
            {
                "training_data": Artifact(Path),
                "deeptb_train_config": BigParameter(dict),
                "input_file": Artifact(Path, optional=True),
            }
        )

    @classmethod
    def get_output_sign(cls):
        return OPIOSign(
            {
                "model": Artifact(Path),
                "log": Artifact(Path),
                "summary": BigParameter(dict),
            }
        )

    @OP.exec_sign_check
    def execute(self, op_in: OPIO) -> OPIO:
        print_banner("dptbflow train step 4: DeePTB training")
        config = op_in["deeptb_train_config"]
        work_dir = Path("deeptb_train")
        work_dir.mkdir(exist_ok=True)
        versions = probe_versions(config.get("version_commands"), work_dir / "software_versions.log")
        unpack_archive(op_in["training_data"], work_dir / "training_data")
        converted = work_dir / "training_data" / "dftio_converted"
        if converted.exists() and not (work_dir / "dftio_converted").exists():
            safe_symlink(work_dir / "dftio_converted", converted.resolve())

        command = config.get("command") or "OMP_NUM_THREADS=64 mpirun -n 1 dptb train {input_file}"
        input_file = Path(config.get("input_file", "dptb-train.json"))
        if op_in.get("input_file"):
            src = Path(op_in["input_file"])
            with set_directory(work_dir):
                if not Path(input_file.name).exists():
                    shutil.copy2(src, input_file.name)
            input_file = Path(input_file.name)
        _prepare_deeptb_input(work_dir / input_file, work_dir / "dftio_converted")

        command = command.replace("{input_file}", str(input_file))

        with set_directory(work_dir):
            ret, out, err = run_command(command, shell=True)
            Path("stdout.log").write_text(out or "", encoding="utf-8")
            Path("stderr.log").write_text(err or "", encoding="utf-8")
            if ret != 0:
                raise RuntimeError(f"DeePTB training command failed: {command}\n{err}")

        outputs = collect_outputs(config.get("output_patterns", ["."]), work_dir)
        archive = pack_paths(outputs, "deeptb_model_outputs.tar.gz", work_dir)
        summary = {
            "step": "deeptb_train",
            "command": command,
            "input_file": str(input_file),
            "n_outputs": len(outputs),
            "versions": versions,
        }
        write_json_log(work_dir / "summary.json", summary)
        return OPIO({"model": archive, "log": (work_dir / "summary.json").absolute(), "summary": summary})


def _prepare_deeptb_input(input_path: Path, converted_root: Path):
    if not input_path.exists() or not converted_root.exists():
        return
    folders = sorted(path.name for path in converted_root.iterdir() if path.is_dir())
    if not folders:
        return
    first = folders[0]
    inferred_prefix = first.rsplit(".", 1)[0] if "." in first else first

    with input_path.open("r", encoding="utf-8") as fp:
        data = json.load(fp)
    data_options = data.setdefault("data_options", {})
    changed = False
    for key in ("train", "validation"):
        section = data_options.get(key)
        if not isinstance(section, dict):
            continue
        root = Path(section.get("root", ""))
        prefix = section.get("prefix")
        current_root = input_path.parent / root
        matches = list(current_root.glob(f"{prefix}.*")) if prefix and current_root.exists() else []
        if matches:
            continue
        section["root"] = "./dftio_converted"
        section["prefix"] = inferred_prefix
        changed = True
    if changed:
        with input_path.open("w", encoding="utf-8") as fp:
            json.dump(data, fp, indent=4)
        print(
            f"[dptbflow] updated DeePTB data_options to root=./dftio_converted, "
            f"prefix={inferred_prefix}"
        )
