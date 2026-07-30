import json
import sys
import types
from pathlib import Path

from dflow.python import OPIO

from dptbflow.args import normalize
from dptbflow.op.postprocess.overlap import (
    ConvertAbacusOverlap,
    _abacus_failure_detail,
    _prepare_get_s_input,
    _split_pp_orb_files,
    _validate_get_s_input,
    _write_kpt,
    _write_get_s_input,
)
from dptbflow.op.postprocess.predict import (
    _install_torch_scatter_fallback,
    _load_override_overlaps,
    _options_with_override_overlap,
    _run_predict_with_dispatcher,
)
from dptbflow.utils.fs import pack_paths, unpack_archive


def test_normalize_auto_override_overlap_defaults():
    config = normalize({"task": {"type": "postprocess"}})
    assert config["postprocess"]["auto_override_overlap"] is False
    assert config["postprocess"]["overlap"]["command"] == "abacus"
    assert "abacus_config" in config["step_configs"]
    assert "deeptb_config" in config["step_configs"]


def test_inputs_type_map_is_the_normalized_source_for_postprocess_and_dpgen():
    config = normalize(
        {
            "inputs": {"type_map": ["Hf", "O"]},
            "postprocess": {"relax": {"type_map": ["legacy"]}},
            "train": {"dpgen": {"param": {"type_map": ["legacy"]}}},
        }
    )
    assert config["inputs"]["type_map"] == ["Hf", "O"]
    assert config["train"]["dpgen"]["param"]["type_map"] == ["Hf", "O"]


def test_normalize_maps_legacy_postprocess_step_config_names():
    config = normalize(
        {
            "step_configs": {
                "overlap_abacus_config": {"template_config": {"image": "abacus"}},
                "overlap_dftio_config": {"template_config": {"image": "dftio"}},
                "deeptb_predict_config": {"template_config": {"image": "deeptb"}},
            }
        }
    )
    assert config["step_configs"]["abacus_config"]["template_config"]["image"] == "abacus"
    assert config["step_configs"]["deeptb_config"]["template_config"]["image"] == "deeptb"


def test_generated_abacus_input_uses_get_s(tmp_path):
    input_path = tmp_path / "INPUT"
    _write_get_s_input(input_path, {"input_params": {"ecutwfc": 100}}, ntypes=2)
    _validate_get_s_input(input_path)
    text = input_path.read_text(encoding="utf-8")
    assert "ntype 2" in text
    assert "calculation get_S" in text


def test_named_get_s_input_is_staged_as_abacus_input(tmp_path):
    source = tmp_path / "INPUT_get_S"
    source.write_text("INPUT_PARAMETERS\ncalculation get_S\n", encoding="utf-8")
    task_dir = tmp_path / "task"
    task_dir.mkdir()

    staged = _prepare_get_s_input(source, task_dir, {}, ntypes=1)

    assert staged == task_dir / "INPUT"
    assert staged.read_text(encoding="utf-8") == source.read_text(encoding="utf-8")


def test_overlap_reuses_and_splits_inputs_pp_orb_files():
    pp_files, orb_files = _split_pp_orb_files(
        [Path("Hf.upf"), Path("O.UPF"), Path("Hf.orb"), Path("O.ORB")]
    )
    assert pp_files == ["Hf.upf", "O.UPF"]
    assert orb_files == ["Hf.orb", "O.ORB"]


def test_abacus_get_s_writes_default_kpt(tmp_path):
    path = tmp_path / "KPT"

    _write_kpt(path, {})

    assert path.read_text(encoding="utf-8") == "K_POINTS\n0\nGamma\n1 1 1 0 0 0\n"


def test_abacus_get_s_writes_configured_kpt(tmp_path):
    path = tmp_path / "KPT"

    _write_kpt(path, {"kpt_grid": [2, 1, 1], "kpt_shift": [0, 0, 0]})

    assert path.read_text(encoding="utf-8").endswith("2 1 1 0 0 0\n")


def test_abacus_failure_detail_includes_stdout_and_output_logs(tmp_path):
    output = tmp_path / "OUT.ABACUS"
    output.mkdir()
    (output / "warning.log").write_text("missing KPT", encoding="utf-8")

    detail = _abacus_failure_detail(tmp_path, "abacus stdout", "")

    assert "abacus stdout" in detail
    assert "missing KPT" in detail


def test_override_overlap_archive_is_matched_by_structure(tmp_path):
    source = tmp_path / "source"
    overlap_dir = source / "overlaps" / "overlap_0000_sample"
    overlap_dir.mkdir(parents=True)
    overlap_file = overlap_dir / "overlaps.h5"
    overlap_file.write_bytes(b"overlap")
    manifest = source / "overlap_manifest.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "index": 0,
                    "source_name": "sample.vasp",
                    "source_stem": "sample",
                    "task_dir": "overlap_0000_sample",
                    "overlap_path": "overlaps/overlap_0000_sample/overlaps.h5",
                }
            ]
        ),
        encoding="utf-8",
    )
    archive = pack_paths([source / "overlaps", manifest], "overlaps.tar.gz", tmp_path)
    structure = tmp_path / "sample.vasp"
    structure.write_text("structure", encoding="utf-8")

    resolved = _load_override_overlaps(archive, tmp_path / "predict", [structure])

    assert len(resolved) == 1
    assert resolved[0].read_bytes() == b"overlap"


def test_override_overlap_is_injected_into_each_target_without_mutation(tmp_path):
    options = {"band": {"kmesh": [2, 2, 2]}, "dos": {"npts": 50}}
    overlap = tmp_path / "overlaps.h5"

    configured = _options_with_override_overlap(options, overlap)

    assert configured["band"]["override_overlap"] == str(overlap)
    assert configured["dos"]["override_overlap"] == str(overlap)
    assert "override_overlap" not in options["band"]


def test_dftio_get_s_conversion_builds_deeptb_overlap_archive(tmp_path, monkeypatch):
    raw = tmp_path / "raw_source"
    task = raw / "overlap_0000_sample" / "OUT.ABACUS"
    task.mkdir(parents=True)
    (task / "SR.csr").write_text("csr", encoding="utf-8")
    manifest = raw / "overlap_manifest.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "index": 0,
                    "source_name": "sample.vasp",
                    "source_stem": "sample",
                    "task_dir": "overlap_0000_sample",
                }
            ]
        ),
        encoding="utf-8",
    )
    archive = pack_paths([raw / "overlap_0000_sample", manifest], "raw.tar.gz", tmp_path)

    class FakeParser:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def __len__(self):
            return 1

        def write(self, idx, **kwargs):
            output = Path(kwargs["outroot"]) / "sample.0"
            output.mkdir(parents=True, exist_ok=True)
            (output / "overlaps.h5").write_bytes(b"h5")

    dftio_module = types.ModuleType("dftio")
    io_module = types.ModuleType("dftio.io")
    parse_module = types.ModuleType("dftio.io.parse")
    parse_module.ParserRegister = FakeParser
    monkeypatch.setitem(sys.modules, "dftio", dftio_module)
    monkeypatch.setitem(sys.modules, "dftio.io", io_module)
    monkeypatch.setitem(sys.modules, "dftio.io.parse", parse_module)
    monkeypatch.chdir(tmp_path)

    result = ConvertAbacusOverlap().execute(
        OPIO(
            {
                "abacus_overlap_data": archive,
                "overlap_config": {"dftio_version_commands": {}},
            }
        )
    )

    extracted = tmp_path / "extracted"
    unpack_archive(result["overlaps"], extracted)
    assert (extracted / "overlaps" / "overlap_0000_sample" / "overlaps.h5").read_bytes() == b"h5"
    converted_manifest = json.loads((extracted / "overlap_manifest.json").read_text(encoding="utf-8"))
    assert converted_manifest[0]["overlap_path"].endswith("overlaps.h5")


def test_dispatcher_prediction_forwards_automatic_overlap(tmp_path, monkeypatch):
    model = tmp_path / "model.pth"
    structure = tmp_path / "sample.vasp"
    overlap = tmp_path / "overlaps.h5"
    model.write_bytes(b"model")
    structure.write_text("structure", encoding="utf-8")
    overlap.write_bytes(b"overlap")
    captured = {}

    def fake_dispatcher(*args, **kwargs):
        captured["forward_files"] = kwargs["forward_files"]

    monkeypatch.setattr("dptbflow.op.postprocess.predict.run_dispatcher_tasks", fake_dispatcher)

    _run_predict_with_dispatcher(
        {"machine": {}, "resources": {}},
        tmp_path / "work",
        model,
        [structure],
        {},
        None,
        ["band", "dos"],
        {"band": {"kmesh": [2, 2, 2]}, "dos": {"npts": 50}},
        [overlap],
    )

    task_dir = tmp_path / "work" / "tasks" / "predict_0000_sample"
    payload = json.loads((task_dir / "predict_input.json").read_text(encoding="utf-8"))
    assert payload["options"]["band"]["override_overlap"] == "override_overlap.h5"
    assert payload["options"]["dos"]["override_overlap"] == "override_overlap.h5"
    assert "override_overlap.h5" in captured["forward_files"][0]


def test_torch_scatter_fallback_supports_sum_and_mean(monkeypatch):
    import torch

    monkeypatch.delitem(sys.modules, "torch_scatter", raising=False)
    real_import = __import__

    def reject_binary(name, *args, **kwargs):
        if name == "torch_scatter":
            raise OSError("incompatible extension")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", reject_binary)
    assert _install_torch_scatter_fallback() is True
    scatter = sys.modules["torch_scatter"]
    src = torch.tensor([[1.0], [3.0], [5.0]])
    index = torch.tensor([0, 0, 1])

    assert torch.equal(scatter.scatter_sum(src, index, dim=0), torch.tensor([[4.0], [5.0]]))
    assert torch.equal(scatter.scatter_mean(src, index, dim=0), torch.tensor([[2.0], [5.0]]))
