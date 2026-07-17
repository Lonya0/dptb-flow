"""dptbflow public API."""

import os
import shutil
import sys

# Patch symlink and hard link functions to fall back to copy on Windows
_original_symlink = os.symlink
_original_link = os.link

def _safe_remove(path):
    try:
        if os.path.islink(path):
            os.remove(path)
        elif os.path.isdir(path):
            shutil.rmtree(path)
        elif os.path.exists(path):
            os.remove(path)
    except OSError:
        pass

def _patched_symlink(src, dst, target_is_directory=False):
    try:
        return _original_symlink(src, dst, target_is_directory=target_is_directory)
    except OSError:
        _safe_remove(dst)
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            dst_dir = os.path.dirname(str(dst))
            if dst_dir:
                os.makedirs(dst_dir, exist_ok=True)
            shutil.copy2(src, dst)

def _patched_link(src, dst):
    try:
        return _original_link(src, dst)
    except OSError:
        _safe_remove(dst)
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            dst_dir = os.path.dirname(str(dst))
            if dst_dir:
                os.makedirs(dst_dir, exist_ok=True)
            shutil.copy2(src, dst)

os.symlink = _patched_symlink
os.link = _patched_link

from dptbflow.args import normalize
from dptbflow.flowgen import FlowGen
from dptbflow.utils.argo import argo_workflow_url, configure_bohrium_runtime, print_argo_url

__all__ = [
    "FlowGen",
    "argo_workflow_url",
    "configure_bohrium_runtime",
    "normalize",
    "print_argo_url",
]
