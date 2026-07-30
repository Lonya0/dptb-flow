"""Helpers for Bohrium-backed Argo Workflow submission."""

from typing import Dict, Optional


DEFAULT_BOHRIUM_WORKFLOW_HOST = "https://workflows.deepmodeling.com"
DEFAULT_BOHRIUM_REPO_KEY = "oss-bohrium"
DEFAULT_BOHRIUM_STORAGE_CLIENT = "dflow.plugins.bohrium.TiefblueClient"
LOCAL_DFLOW_HOSTS = {None, "", "https://127.0.0.1:2746", "http://127.0.0.1:2746"}


def configure_bohrium_runtime(config: Dict, configure_dflow: bool = True) -> None:
    """Apply dflow, dflow S3, and Bohrium plugin settings from config.

    dflow captures ``host`` and related settings when ``Workflow`` is
    constructed, so this must run before creating a workflow object.
    """
    bohrium_config = config.get("bohrium_config") or {}
    dflow_overrides = config.get("dflow_config") or {}
    dflow_s3_overrides = config.get("dflow_s3_config") or {}

    if not bohrium_config and not dflow_overrides and not dflow_s3_overrides:
        return

    if not configure_dflow:
        if bohrium_config:
            _configure_bohrium_plugin(bohrium_config)
        return

    from dflow import config as dflow_config
    from dflow import s3_config

    for key, value in dflow_overrides.items():
        if value is not None:
            dflow_config[key] = value

    for key, value in dflow_s3_overrides.items():
        if value is not None:
            s3_config[key] = value

    if bohrium_config:
        _configure_bohrium_plugin(bohrium_config)

        host = bohrium_config.get("host", dflow_config.get("host"))
        if host in LOCAL_DFLOW_HOSTS:
            host = DEFAULT_BOHRIUM_WORKFLOW_HOST
        dflow_config["host"] = host

        k8s_api_server = bohrium_config.get(
            "k8s_api_server",
            dflow_config.get("k8s_api_server") or host,
        )
        if k8s_api_server in LOCAL_DFLOW_HOSTS:
            k8s_api_server = host
        dflow_config["k8s_api_server"] = k8s_api_server

        s3_config["repo_key"] = bohrium_config.get(
            "repo_key",
            s3_config.get("repo_key") or DEFAULT_BOHRIUM_REPO_KEY,
        )
        storage_client = bohrium_config.get(
            "storage_client",
            s3_config.get("storage_client") or DEFAULT_BOHRIUM_STORAGE_CLIENT,
        )
        s3_config["storage_client"] = _resolve_storage_client(storage_client)


def _resolve_storage_client(storage_client):
    if not isinstance(storage_client, str):
        return storage_client

    from dflow.common import import_func

    return import_func(storage_client)()


def _configure_bohrium_plugin(bohrium_config: Dict) -> None:
    try:
        from dflow.plugins import bohrium
    except ImportError:
        return

    for key in (
        "username",
        "phone",
        "password",
        "authorization",
        "project_id",
        "ticket",
        "access_key",
        "app_key",
    ):
        if bohrium_config.get(key) is not None:
            bohrium.config[key] = str(bohrium_config[key])

    for key in ("bohrium_url", "tiefblue_url", "openapi_url"):
        if bohrium_config.get(key):
            bohrium.config[key] = bohrium_config[key]

    if hasattr(bohrium, "update_headers"):
        bohrium.update_headers()


def _dflow_config_value(key: str):
    try:
        from dflow import config as dflow_config
    except ImportError:
        return None
    return dflow_config.get(key)


def _normalize_bohrium_host(host) -> Optional[str]:
    if host in LOCAL_DFLOW_HOSTS:
        return None
    if host:
        return str(host).rstrip("/")
    return None


def _first_attr(name: str, *objects):
    for obj in objects:
        if obj is None:
            continue
        value = getattr(obj, name, None)
        if value:
            return value
    return None


def argo_workflow_url(workflow, fallback_workflow=None) -> Optional[str]:
    """Return the Argo Workflow UI URL for a submitted dflow workflow."""
    workflow_id = _first_attr("id", workflow, fallback_workflow)
    if not workflow_id:
        return None

    host = (
        _normalize_bohrium_host(_dflow_config_value("host"))
        or _normalize_bohrium_host(_first_attr("host", workflow, fallback_workflow))
        or DEFAULT_BOHRIUM_WORKFLOW_HOST
    )
    namespace = (
        _first_attr("namespace", workflow, fallback_workflow)
        or _dflow_config_value("namespace")
        or "argo"
    )
    if not namespace:
        return None

    return f"{host}/workflows/{namespace}/{workflow_id}"


def print_argo_url(
    workflow,
    prefix: str = "[dptbflow]",
    fallback_workflow=None,
) -> Optional[str]:
    """Print and return the Argo Workflow UI URL when it is available."""
    url = argo_workflow_url(workflow, fallback_workflow=fallback_workflow)
    if url:
        print(f"{prefix} Argo workflow URL: {url}")
    else:
        print(
            f"{prefix} Argo workflow URL unavailable: "
            "workflow id, host, or namespace is missing"
        )
    return url
