# dptb-flow

`dptb-flow` 是一个面向 DeePTB 训练与后处理任务的 dflow 工作流封装包。它把 AIMD 采样、DP-GEN 主动学习、第一性原理标注、dftio 数据转换、DeePTB 训练，以及训练后结构弛豫和 DeePTB 预测组织成可提交到 Bohrium 的自动化流程。

当前版本的远程任务提交路径主要围绕 Bohrium 和 dpdispatcher 构建。示例配置中的 `executor.machine_dict` 使用 `batch_type: Bohrium` 和 `context_type: Bohrium`，因此实际提交前需要先把 Bohrium 账号、项目和资源配置改成自己的信息。

## 主要功能

- `train` 工作流：从初始结构出发，执行 AIMD、DP-GEN 训练/探索/FP 标注、dftio 数据集生成和 DeePTB 模型训练。
- `postprocess` 工作流：对结构进行可选 DeePMD/LAMMPS 弛豫，然后用 DeePTB 模型生成 Hamiltonian、DOS、band 等结果。
- `postprocess.auto_override_overlap`：可在预测前自动执行 ABACUS `get_S`，通过 dftio 转换为 `overlaps.h5`，并按结构传入 DeePTB 的 `override_overlap`。
- Python API：可以直接使用 `FlowGen` 构造完整工作流，也可以单独调用 `make_aimd_step`、`make_dpgen_step`、`make_fp_dftio_step`、`make_deeptb_train_step`、`make_relax_step` 和 `make_predict_step` 组装自定义工作流。
- CLI：提供 `dptbflow train CONFIG.json` 和 `dptbflow postprocess CONFIG.json` 两个入口。
- 远程运行支持：通过 dflow 的 `PythonOPTemplate` 和 dpdispatcher 的 Bohrium executor 提交容器任务。

## 安装

建议在 Python 3.10 到 3.11 环境中安装：

```bash
python -m pip install -e .
```

安装后可以检查命令行入口：

```bash
dptbflow --help
```

如果没有把包安装到当前环境，也可以在仓库根目录通过 `PYTHONPATH` 调用：

```bash
PYTHONPATH=/path/to/dptb-flow python -m dptbflow --help
```

`pyproject.toml` 中声明的 Python 依赖包括 `numpy`、`pydflow`、`dpdispatcher` 和 `dpgen`。远程容器中还需要能运行具体科学计算命令，例如 `dp`、`lmp`、`abacus`、`dftio`、`dptb` 等。示例配置里提供的镜像已经按当前流程配置过，可以直接运行示例所需命令。

## Bohrium 配置

当前示例只能基于 Bohrium 提交任务。运行前至少需要修改 `example/api/train.json` 和 `example/api/postprocess.json` 中的 `bohrium_config`：

```json
{
  "bohrium_config": {
    "username": "your-email@example.com",
    "password": "your-password",
    "project_id": 123456
  }
}
```

字段说明：

- `username`：Bohrium 登录邮箱。代码会把它注入到 dflow Bohrium 插件配置，也会作为 dpdispatcher Bohrium `remote_profile.email` 使用。
- `password`：Bohrium 密码或可用凭据。不要把自己的真实密码提交到公共仓库。
- `project_id`：Bohrium 项目 ID。代码会在 dpdispatcher 内部转换为 `program_id`。

`bohrium_config` 还可以设置 dflow/Argo 和对象存储相关字段；未显式设置时会使用 Bohrium 工作流服务的默认值：

```json
{
  "bohrium_config": {
    "host": "https://workflows.deepmodeling.com",
    "k8s_api_server": "https://workflows.deepmodeling.com",
    "repo_key": "oss-bohrium",
    "storage_client": "dflow.plugins.bohrium.TiefblueClient"
  }
}
```

`dptb-flow` 会在创建 dflow `Workflow` 前应用这些设置，使工作流提交到 Bohrium 对应的 Argo Workflow 服务。

每个远程步骤还需要配置 Bohrium 资源，位置在 `step_configs.<step>_config.executor.machine_dict.remote_profile.input_data`：

```json
{
  "job_type": "container",
  "platform": "ali",
  "scass_type": "c32_m128_cpu"
}
```

常用步骤与配置项：

- `run_train_config`：DP-GEN 中的 DeePMD 训练阶段，示例使用 GPU 资源和 `deepmd-kit` 镜像。
- `run_explore_config`：DP-GEN 模型偏差探索阶段，示例使用 GPU 资源和 `lmp` 命令。
- `run_fp_config`：DP-GEN FP 阶段，示例使用 CPU 资源和 ABACUS 镜像。
- `run_dptb_config`：dftio 转换和 DeePTB 训练阶段，示例使用 `dptb-for-pilot` 镜像。
- `relax_config`：后处理结构弛豫阶段，`postprocess.relax.type` 为 `pass` 时不会真正运行弛豫计算。
- `deeptb_config`：后处理 DeePTB 预测阶段。
- `abacus_config`：开启 `postprocess.auto_override_overlap` 时运行 ABACUS `get_S`。
- `deeptb_config` 同时用于 dftio 转换，把 `get_S` 输出的 `OUT.ABACUS/SR.csr` 映射为 DeePTB 使用的 `overlaps.h5`。

自动覆盖 overlap 时还需要配置 `postprocess.overlap.input_path`（其中必须包含
`calculation get_S`）、`inputs.type_map` 和 `inputs.pp_orb_paths`。Overlap 步骤会
直接复用这些输入，并按 `.orb` 后缀区分轨道文件和赝势文件。若不提供 INPUT 文件，工作流会根据
`postprocess.overlap.input_params` 自动生成最小的 `get_S` INPUT。该模式使用 dftio
对 `get_S` 的支持，因此运行镜像中的 dftio 版本必须包含对应功能。
当前实现按 dftio `6528ce3`（`get_S calculation support`）及之后版本的
`OUT.ABACUS/SR.csr` 约定工作。

## 镜像设置

镜像字段位于每个 step config 的 `template_config.image`，例如：

```json
{
  "step_configs": {
    "run_dptb_config": {
      "template_config": {
        "image": "registry.dp.tech/dptech/dp/native/prod-35271/dptb-for-pilot:7.10"
      }
    }
  }
}
```

示例中已经给出可运行镜像：

- `registry.dp.tech/dptech/deepmd-kit:3.0.1-cuda12.1`：用于 DeePMD 训练、LAMMPS 探索和可选结构弛豫。
- `registry.dp.tech/dptech/abacus:3.9.0.2`：用于 ABACUS FP 计算。
- `registry.dp.tech/dptech/dp/native/prod-35271/dptb-for-pilot:7.10`：用于 dftio 转换、DeePTB 训练和后处理预测。

如果需要手动替换镜像，必须确认新镜像中有对应步骤需要的命令和 Python 包。至少检查：

```bash
dp --version
lmp -h
abacus --version
python -c "import dftio; print(getattr(dftio, '__version__', 'unknown'))"
python -c "import importlib.metadata as m; print(m.version('dptb'))"
python -c "import dflow, dpdispatcher, dpgen, dpdata; print('ok')"
```

对于 DP-GEN 内部通过 dpdispatcher 提交的任务，`dptb-flow` 会把 `template_config.image` 同步到 Bohrium `remote_profile.input_data.image_name`。因此替换镜像时不仅要改外层 dflow step 的镜像，也要保证该镜像能在 DP-GEN 的 train、model_devi、fp 子任务中运行对应命令。

## 配置文件结构

完整工作流配置是 JSON 文件，核心字段如下：

- `name`：工作流名称。
- `task.type`：`train` 或 `postprocess`。
- `bohrium_config`：Bohrium 账号和项目配置。
- `default_step_config`：所有步骤的默认 dflow step 配置，常用于设置默认镜像。
- `step_configs`：各步骤的镜像、executor、Bohrium 资源、命令和并行切片参数。
- `inputs`：输入结构、赝势/轨道文件、DeePMD 模型、DeePTB 模型或 DeePTB 训练输入文件。
- `train`：训练流程参数，包括 AIMD、DP-GEN、FP/dftio 和 DeePTB 训练。
- `postprocess`：后处理参数，包括结构弛豫和 DeePTB 预测目标。
- `upload_python_package_names` / `upload_python_packages`：随 PythonOP 上传到远程运行环境的 Python 包名或本地路径。

JSON 中的 `_comment` 和 `comment` 字段会在 `normalize()` 时递归移除，可以用于写配置说明。

## 使用 CLI 运行示例

示例位于 `example/api`。因为示例配置使用相对路径，建议进入该目录后运行。

训练示例：

```bash
cd example/api
dptbflow train train.json
```

后处理示例：

```bash
cd example/api
dptbflow postprocess postprocess.json
```

只构建工作流、不提交：

```bash
dptbflow train train.json --no-submit
dptbflow postprocess postprocess.json --no-submit
```

使用 dflow debug 模式：

```bash
dptbflow train train.json --debug
dptbflow postprocess postprocess.json --debug
```

注意：`--debug` 会启用 dflow debug mode，但配置中的 dpdispatcher/Bohrium 远程任务仍依赖 Bohrium 配置和远程资源。当前 examples 的主要提交方式仍然是 Bohrium。

正常提交后，程序会打印 Argo Workflow 可视化页面地址，例如：

```text
[dptbflow] Argo workflow URL: https://workflows.deepmodeling.com/workflows/argo/<workflow-id>
```

dflow 自身也会打印 `Workflow link`。`dptb-flow` 额外提供 `dptbflow.print_argo_url(workflow)` 和 `dptbflow.argo_workflow_url(workflow)`，方便在自定义脚本中统一获取同一个 URL。

`--debug` 是本地 dflow debug mode，不会生成远端 Argo Workflow 页面，因此不会打印 Argo URL。

## 使用 Python API 运行示例

完整训练流程：

```bash
cd example/api
python run_train.py
```

完整后处理流程：

```bash
cd example/api
python run_postprocess.py
```

`run_train.py` 的核心逻辑是：

```python
import json

import dptbflow
from dptbflow.flowgen import FlowGen

with open("train.json", "r", encoding="utf-8") as fp:
    config = json.load(fp)

config = dptbflow.normalize(config)
workflow = FlowGen(config, debug=True)
workflow.submit()
```

如果已经安装了 `dptbflow`，可以直接运行。如果没有安装，需要在仓库根目录或设置 `PYTHONPATH` 后运行。

## example/api 说明

`example/api` 是推荐入口，包含完整配置和输入文件：

- `train.json`：训练工作流配置。
- `postprocess.json`：后处理工作流配置。
- `dptb-train.json`：DeePTB 训练输入文件。
- `run_train.py`：使用 Python API 提交训练工作流。
- `run_postprocess.py`：使用 Python API 提交后处理工作流。
- `init_confs/10_0.vasp`：初始结构。
- `init_confs/C.upf` 和 `init_confs/C_gga_8au_100Ry_2s2p1d.orb`：ABACUS 赝势和轨道文件。
- `frozen_model.pb`：后处理弛豫示例使用的 DeePMD 模型。
- `mix.ep636.pth`：后处理预测示例使用的 DeePTB 模型。

训练流程会按顺序执行：

1. `train-aimd`：运行 `train.aimd.command`，生成 AIMD/初始数据。
2. `train-dpgen-round-N`：按 `train.dpgen.stages` 运行 DP-GEN 各阶段。
3. `train-fp-dftio`：运行 FP 命令并转换成 DeePTB 可读取的 dftio 数据。
4. `train-deeptb`：执行 `train.deeptb_train.command` 训练 DeePTB 模型。

后处理流程会按顺序执行：

1. `postprocess-relax`：根据 `postprocess.relax.type` 决定是否弛豫结构。示例中为 `pass`，即直接传递输入结构。
2. `postprocess-predict`：根据 `postprocess.predict.targets` 生成 `hamiltonian`、`dos`、`band` 等结果。

## example/custom_flow 说明

`example/custom_flow` 展示如何把完整流程拆成多个 dflow step 组合，便于调试单个阶段或插入自定义步骤。脚本都会读取 `../api/train.json` 或 `../api/postprocess.json`。

训练拆分示例：

```bash
cd example/custom_flow
python train_step1_aimd.py
python train_step2_dpgen.py
python train_step3_dataset_and_train.py
```

后处理拆分示例：

```bash
cd example/custom_flow
python postprocess_step1_relax.py
python postprocess_step2_predict.py
```

这些脚本使用的主要 API：

- `make_aimd_step(config)`：创建 AIMD step。
- `make_dpgen_step(config, seed_data, round_index=1)`：基于 AIMD 输出创建 DP-GEN step。
- `make_fp_dftio_step(config, sampled_data)`：把 DP-GEN 采样结果转换成 DeePTB 训练数据。
- `make_deeptb_train_step(config, training_data)`：创建 DeePTB 训练 step。
- `make_relax_step(config)`：创建结构弛豫 step。
- `make_predict_step(config, relaxed_systems)`：创建 DeePTB 预测 step。

如果自己编写类似的自定义脚本，并且直接使用 dflow `Workflow`，需要在创建 `Workflow` 前调用：

```python
config = dptbflow.normalize(config)
dptbflow.configure_bohrium_runtime(config)
workflow = Workflow(name="my-workflow")
```

这样 Argo host、Kubernetes API server、Bohrium 对象存储和凭据会在 Workflow 构造前生效，提交后 `dptbflow.print_argo_url(workflow)` 才能打印正确的 Bohrium Argo 页面地址。

## 常见修改点

- 修改 Bohrium 账号：更新 `bohrium_config.username`、`bohrium_config.password`、`bohrium_config.project_id`。
- 修改资源规格：更新 `step_configs.*.executor.machine_dict.remote_profile.input_data.scass_type`。
- 修改镜像：更新对应步骤的 `step_configs.*.template_config.image`，并确认镜像内命令可运行。
- 跳过 AIMD：设置 `train.skip_aimd` 为 `true`。
- 修改 DP-GEN 阶段：调整 `train.dpgen.stages`。
- 修改 DeePTB 训练输入：更新 `train.deeptb_train.input_file` 或 `inputs.dptb_train_input_path`。
- 修改后处理目标：调整 `postprocess.predict.targets` 和 `postprocess.predict.options`。

## 注意事项

- 当前 examples 的远程执行路径依赖 Bohrium，未提供本地集群、Slurm 或其他云平台的完整示例。
- 配置文件中的相对路径按运行命令时的当前工作目录解析。运行 `example/api/train.json` 时建议先 `cd example/api`。
- 真实 Bohrium 凭据应通过私有配置或环境管理，避免提交到公开仓库。
- 替换镜像后需要自己确认镜像可以运行对应命令，否则工作流可能在远程任务启动后失败。
