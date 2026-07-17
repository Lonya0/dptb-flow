from copy import deepcopy
from pathlib import Path
from typing import Iterable, List, Optional


def run_dispatcher_tasks(
    dispatcher_config: dict,
    work_base: Path,
    task_dirs: Iterable[Path],
    command: str,
    forward_common_files: Optional[List[str]] = None,
    forward_files: Optional[List[str]] = None,
    backward_files: Optional[List[str]] = None,
    outlog: str = "stdout.log",
    errlog: str = "stderr.log",
):
    """Submit prepared task directories through dpdispatcher."""
    if not dispatcher_config:
        raise ValueError("dispatcher_config is required for dpdispatcher submission")
    if not command:
        raise ValueError("command is required for dpdispatcher submission")

    from dpdispatcher import Machine, Resources, Submission, Task

    work_base = Path(work_base).absolute()
    machine_dict = deepcopy(dispatcher_config["machine"])
    machine_dict["local_root"] = "/"
    machine = Machine.load_from_dict(machine_dict)
    resources = Resources.load_from_dict(deepcopy(dispatcher_config["resources"]))

    tasks = []
    task_dirs = list(task_dirs)
    per_task_forward_files = (
        bool(forward_files)
        and isinstance(forward_files[0], (list, tuple))
    )
    for idx, task_dir in enumerate(task_dirs):
        task_dir = Path(task_dir).absolute()
        task_forward_files = forward_files[idx] if per_task_forward_files else forward_files
        tasks.append(
            Task(
                command=command,
                task_work_path=str(task_dir.relative_to(work_base)),
                forward_files=list(task_forward_files or []),
                backward_files=list(backward_files or []),
                outlog=outlog,
                errlog=errlog,
            )
        )

    submission = Submission(
        work_base=str(work_base),
        machine=machine,
        resources=resources,
        task_list=tasks,
        forward_common_files=list(forward_common_files or []),
        backward_common_files=[],
    )
    submission.run_submission(clean=dispatcher_config.get("clean", True))
    if machine_dict.get("context_type") == "Bohrium":
        for job in submission.belonging_jobs:
            exit_code = _get_bohrium_exit_code(machine, job)
            if exit_code is not None and exit_code != 0:
                raise RuntimeError(f"dpdispatcher task failed with exit code {exit_code}")
    return submission


def _get_bohrium_exit_code(machine, job) -> Optional[int]:
    """Return Bohrium exit code across dpdispatcher versions when available."""
    get_exit_code = getattr(machine, "get_exit_code", None)
    if callable(get_exit_code):
        return get_exit_code(job)

    get_job_detail = getattr(machine, "_get_job_detail", None)
    if not callable(get_job_detail):
        return None

    job_id = job.job_id
    group_id = getattr(machine, "group_id", None)
    if isinstance(job_id, str) and ":job_group_id:" in job_id:
        job_id, group_id = job_id.split(":job_group_id:", 1)

    parse_job_id = getattr(machine, "_parse_job_id", None)
    if callable(parse_job_id):
        job_id = parse_job_id(job_id)

    try:
        check_return = get_job_detail(job_id, group_id)
    except TypeError:
        check_return = get_job_detail(job_id)

    if not isinstance(check_return, dict):
        return None
    return check_return.get("exitCode")
