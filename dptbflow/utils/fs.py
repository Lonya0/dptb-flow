import os
import shutil
import tarfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, List, Optional

_ORIGINAL_SYMLINK = os.symlink
_SYMLINK_PATCHED = False


def patch_symlink_copy_fallback():
    global _SYMLINK_PATCHED
    if _SYMLINK_PATCHED:
        return

    def _symlink_or_copy(src, dst, target_is_directory=False, *args, **kwargs):
        try:
            return _ORIGINAL_SYMLINK(src, dst, target_is_directory=target_is_directory, *args, **kwargs)
        except OSError:
            src_path = Path(src)
            dst_path = Path(dst)
            if dst_path.exists() or dst_path.is_symlink():
                return None
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            if src_path.is_dir():
                shutil.copytree(src_path, dst_path, dirs_exist_ok=True)
            else:
                shutil.copy2(src_path, dst_path)
            return None

    os.symlink = _symlink_or_copy
    _SYMLINK_PATCHED = True


@contextmanager
def set_directory(path: Path):
    cwd = Path().absolute()
    path.mkdir(exist_ok=True, parents=True)
    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(cwd)


def safe_symlink(link_name, target):
    link = Path(link_name)
    target = Path(target)
    if link.exists() or link.is_symlink():
        return
    try:
        link.symlink_to(target)
    except OSError:
        if target.is_dir():
            shutil.copytree(target, link, dirs_exist_ok=True)
        else:
            shutil.copy2(target, link)


def _prepare_symlinks_for_archive(path: Path):
    path = Path(path)
    if not path.exists() and not path.is_symlink():
        return

    roots = [path.resolve()] if path.is_dir() else [path.parent.resolve()]

    def is_inside_roots(target: Path) -> bool:
        for root in roots:
            try:
                target.resolve().relative_to(root)
                return True
            except ValueError:
                continue
        return False

    def normalize_link(link: Path):
        if not link.is_symlink():
            return
        target_name = os.readlink(link)
        target = Path(target_name)
        if not target.is_absolute():
            target = link.parent / target
        if not target.exists():
            return
        target = target.resolve()
        if is_inside_roots(target):
            rel_target = os.path.relpath(target, link.parent.resolve())
            if target_name != rel_target:
                link.unlink()
                link.symlink_to(rel_target, target_is_directory=target.is_dir())
            return

        link.unlink()
        if target.is_dir():
            shutil.copytree(target, link, symlinks=True)
        else:
            shutil.copy2(target, link)

    if path.is_symlink():
        normalize_link(path)
        return
    if path.is_file():
        return

    for current, dirs, files in os.walk(path, followlinks=False):
        current_path = Path(current)
        for name in list(dirs) + files:
            normalize_link(current_path / name)


def pack_paths(paths: Iterable[Path], archive_name: str, work_dir: Optional[Path] = None) -> Path:
    work_dir = Path(".") if work_dir is None else Path(work_dir)
    archive_path = (work_dir / archive_name).absolute()
    with tarfile.open(archive_path, "w:gz") as tar:
        for path in paths:
            path = Path(path)
            if not path.exists():
                print(f"[dptbflow][warning] missing path skipped: {path}")
                continue
            _prepare_symlinks_for_archive(path)
            tar.add(path, arcname=path.name)
    return archive_path


def unpack_archive(archive_file_path: Path, unpack_dir: Path) -> List[Path]:
    archive_file_path = Path(archive_file_path)
    unpack_dir = Path(unpack_dir)
    if not archive_file_path.exists():
        raise FileNotFoundError(f"Archive not found: {archive_file_path}")
    unpack_dir.mkdir(parents=True, exist_ok=True)

    def within_directory(directory: Path, target: Path) -> bool:
        try:
            target.resolve().relative_to(directory.resolve())
            return True
        except ValueError:
            return False

    extracted = []
    with tarfile.open(archive_file_path, "r:gz") as tar:
        for member in tar.getmembers():
            member_path = unpack_dir / member.name
            if not within_directory(unpack_dir, member_path):
                raise RuntimeError(f"Unsafe archive member path: {member.name}")
        tar.extractall(path=unpack_dir)
        for member in tar.getmembers():
            if member.isfile() or member.isdir():
                extracted.append((unpack_dir / member.name).absolute())
    return extracted


def collect_outputs(patterns, root: Path = Path(".")) -> List[Path]:
    root = Path(root)
    if patterns is None:
        patterns = ["."]
    if isinstance(patterns, str):
        patterns = [patterns]
    results = []
    for pattern in patterns:
        if pattern in (".", "", "./"):
            if root.exists():
                results.append(root)
            continue
        matches = list(root.glob(pattern))
        if not matches and (root / pattern).exists():
            matches = [root / pattern]
        results.extend(path for path in matches if path.exists())
    seen = set()
    unique = []
    for path in results:
        key = path.resolve()
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def to_deepmd_labeled_system(structure_path, output_dir, type_map, fmt="vasp/poscar"):
    """Convert a structure file into a minimal DeePMD-kit labeled system.

    The resulting directory contains ``type.raw``, ``type_map.raw`` and
    ``set.000`` so that dpgen's ``expand_sys_str`` and ``detect_batch_size``
    can consume it as initial training data. Energies and forces are filled
    with zeros, which is sufficient for placeholder/example workflows where no
    real DFT data is available yet.
    """
    import numpy as np
    import dpdata

    structure_path = Path(structure_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    system = dpdata.System(str(structure_path), fmt=fmt, type_map=list(type_map))
    labeled = dpdata.LabeledSystem()
    labeled.data = dict(system.data)
    n_atoms = int(sum(system["atom_numbs"]))
    labeled.data["energies"] = np.array([0.0])
    labeled.data["forces"] = np.zeros((1, n_atoms, 3))
    labeled.to("deepmd/npy", str(output_dir))
    return output_dir
