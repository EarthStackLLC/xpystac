import importlib
from typing import Any


def _import_optional_dependency(name):
    try:
        module = importlib.import_module(name)
    except ImportError as e:
        raise ImportError(f"Missing optional dependency '{name}'") from e
    return module


def _is_item_search(obj: Any):
    """Whether object is an instance of class pystac_client.ItemSearch.

    Note: this function does not import pystac_client in the interest of
    speed.
    """
    return obj.__class__.__name__ == "ItemSearch"


ICECHUNK_MEDIA_TYPES = {"application/vnd.zarr+icechunk", "application/vnd.icechunk"}
ICECHUNK_FIELDS = (
    "icechunk:snapshot_id",
    "icechunk:virtual_chunk_containers",
    "icechunk:storage",
)


def _media_type(asset) -> str | None:
    """The media type without parameters: ``application/vnd.zarr; version=3`` ->
    ``application/vnd.zarr``."""
    if not asset.media_type:
        return None
    return asset.media_type.split(";")[0].strip().lower()


def _is_icechunk(asset) -> bool:
    """An Icechunk media type, or a Zarr media type on an asset with a snapshot pin."""
    media_type = _media_type(asset)
    if media_type in ICECHUNK_MEDIA_TYPES:
        return True
    # a plain Zarr type counts only with a snapshot pin, as in the ESGF readers
    return (
        media_type in {"application/vnd.zarr", "application/vnd+zarr"}
        and "icechunk:snapshot_id" in asset.extra_fields
    )
