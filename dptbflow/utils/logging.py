import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Iterable, Optional

from dflow.config import config
from dflow.utils import run_command as dflow_run_command


def print_banner(title: str):
    line = "=" * max(16, len(title) + 8)
    print(f"\n{line}\n  {title}\n{line}")


def write_json_log(path: Path, payload: Dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2, ensure_ascii=False)


def run_command(cmd, shell: bool = True):
    if shell and isinstance(cmd, str) and shutil.which("mpirun") is None:
        normalized = re.sub(r"(^|\s)mpirun\s+-(?:n|np)\s+\d+\s+", r"\1", cmd, count=1)
        if normalized != cmd:
            print(f"[dptbflow] mpirun not found; running without launcher: {normalized}")
            cmd = normalized
    interactive = config["mode"] != "debug"
    return dflow_run_command(cmd, raise_error=False, try_bash=shell, interactive=interactive)


def probe_versions(commands: Optional[Dict[str, str]], log_path: Path = Path("software_versions.log")) -> Dict[str, str]:
    versions = {}
    if not commands:
        return versions
    lines = []
    for name, command in commands.items():
        try:
            ret = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=30,
            )
            output = (ret.stdout or ret.stderr or "").strip()
            versions[name] = output.splitlines()[0] if output else f"exit={ret.returncode}"
        except Exception as exc:
            versions[name] = f"unavailable: {exc}"
        lines.append(f"[{name}] {versions[name]}")
        print(f"[dptbflow][version] {name}: {versions[name]}")
    Path(log_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return versions


def default_version_commands(software: Iterable[str]) -> Dict[str, str]:
    mapping = {
        "abacus": "abacus --version",
        "lammps": "lmp -h | head -n 1",
        "deepmd": "dp --version",
        "deeptb": "dptb --version",
        "dftio": "python -c \"import dftio; print(getattr(dftio, '__version__', 'unknown'))\"",
        "dpgen": "dpgen --version",
    }
    return {name: mapping[name] for name in software if name in mapping}
