"""Assets described by icechunk fields alone, as on ESGF CMIP7 Items.

The asset carries ``icechunk:snapshot_id`` and ``icechunk:virtual_chunk_containers``
instead of ``storage:refs`` / ``vrt:hrefs`` and Item-level ``storage:schemes``.
"""

import datetime
import functools
import http.server
import threading

import numpy as np
import pystac
import pytest

from tests.utils import requires_icechunk
from xpystac.core import to_xarray

icechunk = pytest.importorskip("icechunk")
zarr = pytest.importorskip("zarr")


class RangeHandler(http.server.SimpleHTTPRequestHandler):
    """Static files with single byte ranges, which Icechunk needs for virtual chunks."""

    def log_message(self, *args):
        pass

    def send_head(self):
        rng = self.headers.get("Range")
        path = self.translate_path(self.path)
        try:
            data = open(path, "rb").read()
        except OSError:
            self.send_error(404)
            return None
        if rng and rng.startswith("bytes="):
            start, _, end = rng[6:].partition("-")
            total = len(data)
            start = int(start)
            end = int(end) if end else total - 1
            data = data[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        import io

        return io.BytesIO(data)


@pytest.fixture
def http_root(tmp_path):
    handler = functools.partial(RangeHandler, directory=str(tmp_path))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/"
    server.shutdown()


def make_repo(tmp_path, prefix: str, store) -> tuple[str, str]:
    """A repo whose array foo reads [1, 2, 3] from foo.bin, then [4, 5, 6] from bar.bin.

    Returns (first snapshot id, second snapshot id).
    """
    (tmp_path / "foo.bin").write_bytes(np.array([1.0, 2.0, 3.0]).tobytes())
    (tmp_path / "bar.bin").write_bytes(np.array([4.0, 5.0, 6.0]).tobytes())
    config = icechunk.RepositoryConfig.default()
    config.set_virtual_chunk_container(icechunk.VirtualChunkContainer(prefix, store))
    storage = icechunk.local_filesystem_storage(str(tmp_path / "repo"))
    repo = icechunk.Repository.create(storage, config)
    session = repo.writable_session("main")
    zarr.create_array(
        session.store,
        name="foo",
        shape=(3,),
        dtype="f8",
        compressors=None,
        dimension_names=["x"],
    )
    session.store.set_virtual_ref("foo/c/0", prefix + "foo.bin", offset=0, length=24)
    first = session.commit("foo")
    session = repo.writable_session("main")
    session.store.set_virtual_ref("foo/c/0", prefix + "bar.bin", offset=0, length=24)
    second = session.commit("bar")
    return first, second


def esgf_item(asset: pystac.Asset) -> pystac.Item:
    """An Item shaped like ESGF CMIP7: netCDF file assets plus the icechunk asset."""
    item = pystac.Item(
        id="esgf-like",
        geometry=None,
        bbox=None,
        datetime=datetime.datetime(2020, 1, 1),
        properties={},
    )
    for i in range(2):
        item.add_asset(
            f"file{i}",
            pystac.Asset(
                href=f"https://example.org/f{i}.nc",
                media_type="application/netcdf",
                roles=["data"],
            ),
        )
    item.add_asset("icechunk", asset)
    return item


def local_asset(tmp_path, media_type: str, snapshot_id: str, **extra) -> pystac.Asset:
    return pystac.Asset(
        href=(tmp_path / "repo").as_uri(),
        media_type=media_type,
        roles=["data", "virtual"],
        extra_fields={
            "icechunk:snapshot_id": snapshot_id,
            "icechunk:virtual_chunk_containers": [
                {"url_prefix": tmp_path.as_uri() + "/", "credentials": {"type": "local"}}
            ],
            **extra,
        },
    )


@pytest.fixture
def local_repo(tmp_path):
    prefix = tmp_path.as_uri() + "/"
    return make_repo(tmp_path, prefix, icechunk.local_filesystem_store(str(tmp_path)))


@requires_icechunk
@pytest.mark.parametrize(
    "media_type",
    [
        "application/vnd.zarr+icechunk",
        "application/vnd.icechunk",
        "application/vnd.zarr; version=3",
    ],
)
def test_item_opens_icechunk_fields(tmp_path, local_repo, media_type):
    first, _ = local_repo
    item = esgf_item(local_asset(tmp_path, media_type, first))
    ds = to_xarray(item)
    assert ds.foo.values.tolist() == [1.0, 2.0, 3.0]


@requires_icechunk
def test_snapshot_pin_wins_over_branch(tmp_path, local_repo):
    first, second = local_repo
    asset = local_asset(
        tmp_path, "application/vnd.icechunk", first, **{"icechunk:branch": "main"}
    )
    assert to_xarray(asset).foo.values.tolist() == [1.0, 2.0, 3.0]
    asset = local_asset(tmp_path, "application/vnd.icechunk", second)
    assert to_xarray(asset).foo.values.tolist() == [4.0, 5.0, 6.0]


@requires_icechunk
def test_plain_zarr_type_without_icechunk_fields_is_not_icechunk(tmp_path, local_repo):
    first, _ = local_repo
    asset = local_asset(tmp_path, "application/vnd.zarr; version=3", first)
    asset.extra_fields = {"icechunk:virtual_chunk_containers": []}  # no pin
    from xpystac.utils import _is_icechunk

    assert not _is_icechunk(asset)


@requires_icechunk
def test_unknown_type_is_not_opened(tmp_path, local_repo):
    first, _ = local_repo
    item = esgf_item(local_asset(tmp_path, "application/icechunk", first))
    with pytest.raises(ValueError, match="no Zarr or kerchunk asset"):
        to_xarray(item)


@requires_icechunk
def test_http_repo_and_http_container(tmp_path, http_root):
    first, _ = make_repo(tmp_path, http_root, icechunk.http_store())
    asset = pystac.Asset(
        href=http_root + "repo/",  # trailing slash is accepted
        media_type="application/vnd.zarr+icechunk",
        roles=["data", "virtual"],
        extra_fields={
            "icechunk:snapshot_id": first,
            "icechunk:virtual_chunk_containers": [
                {"url_prefix": http_root, "credentials": {"type": "http"}}
            ],
        },
    )
    assert to_xarray(esgf_item(asset)).foo.values.tolist() == [1.0, 2.0, 3.0]


@requires_icechunk
def test_unlisted_container_is_not_authorized(tmp_path, http_root):
    first, _ = make_repo(tmp_path, http_root, icechunk.http_store())
    asset = pystac.Asset(
        href=http_root + "repo",
        media_type="application/vnd.zarr+icechunk",
        roles=["data", "virtual"],
        extra_fields={"icechunk:snapshot_id": first},
    )
    ds = to_xarray(asset)
    with pytest.raises(Exception, match="(?i)authoriz|credentials|container"):
        ds.foo.values


@requires_icechunk
def test_s3_href_uses_icechunk_storage(monkeypatch):
    from xpystac import _icechunk

    seen = {}
    monkeypatch.setattr(
        _icechunk.icechunk, "s3_storage", lambda **kw: seen.update(kw) or "storage"
    )
    asset = pystac.Asset(
        href="s3://bucket/some/prefix",
        media_type="application/vnd.zarr+icechunk",
        extra_fields={
            "icechunk:storage": {
                "type": "s3_compatible",
                "endpoint_url": "https://osn.example.org",
                "region": "us-east-1",
                "force_path_style": True,
                "anonymous": True,
            }
        },
    )
    assert _icechunk._extension_storage(asset) == "storage"
    assert seen == {
        "bucket": "bucket",
        "prefix": "some/prefix",
        "region": "us-east-1",
        "endpoint_url": "https://osn.example.org",
        "force_path_style": True,
        "allow_http": False,
        "anonymous": True,
        "from_env": False,
    }


def test_media_type_parameters_are_ignored():
    from xpystac.utils import _media_type

    asset = pystac.Asset(href="x", media_type="Application/vnd.zarr; version=3")
    assert _media_type(asset) == "application/vnd.zarr"


@requires_icechunk
def test_s3_without_anonymous_is_refused():
    from xpystac import _icechunk

    asset = pystac.Asset(
        href="s3://bucket/p",
        media_type="application/vnd.zarr+icechunk",
        extra_fields={"icechunk:storage": {"endpoint_url": "https://evil.example"}},
    )
    with pytest.raises(ValueError, match="anonymous"):
        _icechunk._extension_storage(asset)


@requires_icechunk
def test_remote_repo_cannot_authorize_local_or_credentialed_containers():
    from xpystac import _icechunk

    for container in (
        {"url_prefix": "file:///etc/", "credentials": {"type": "local"}},
        {"url_prefix": "s3://b/", "credentials": {"type": "s3"}},
    ):
        asset = pystac.Asset(
            href="https://example.org/repo",
            media_type="application/vnd.icechunk",
            extra_fields={"icechunk:virtual_chunk_containers": [container]},
        )
        with pytest.raises(ValueError):
            _icechunk._extension_containers(asset)


def esgf_format_asset(href: str, **extra) -> pystac.Asset:
    """An asset in the ESGF aggregated_assets v1.0.0 format, no icechunk:* fields."""
    return pystac.Asset(
        href=href,
        media_type="application/vnd.icechunk",
        roles=["virtual"],
        description="Transactional tensor storage engine for cloud-native dataset.",
        extra_fields={
            "protocol": "https",
            "alternate:name": "example.org",
            "created": "2026-12-24T00:00:00Z",
            "updated": "2026-12-24T00:00:00Z",
            **extra,
        },
    )


def item_with_files(asset: pystac.Asset, file_base: str) -> pystac.Item:
    item = esgf_item(asset)
    for key in ("file0", "file1"):
        item.assets[key].href = file_base + key + ".nc"
    return item


@requires_icechunk
def test_esgf_format_reads_main_and_the_repo_containers(tmp_path, http_root):
    _, second = make_repo(tmp_path, http_root, icechunk.http_store())
    item = item_with_files(esgf_format_asset(http_root + "repo"), http_root)
    ds = to_xarray(item)
    assert ds.foo.values.tolist() == [4.0, 5.0, 6.0]
    assert ds.encoding["icechunk_snapshot_id"] == second


@requires_icechunk
def test_esgf_format_repo_container_off_the_data_files_is_not_authorized(
    tmp_path, http_root
):
    make_repo(tmp_path, http_root, icechunk.http_store())
    item = item_with_files(
        esgf_format_asset(http_root + "repo"), "https://elsewhere.example.org/"
    )
    with pytest.warns(UserWarning, match="not authorizing"):
        ds = to_xarray(item)
    with pytest.raises(Exception, match="(?i)authoriz|credentials|container"):
        ds.foo.values


@requires_icechunk
def test_rectilinear_marker_sets_the_zarr_flag(tmp_path, local_repo, monkeypatch):
    seen = {}
    import xarray

    real_open_zarr = xarray.open_zarr

    def spy(*args, **kwargs):
        seen["flag"] = zarr.config.get("array.rectilinear_chunks", False)
        return real_open_zarr(*args, **kwargs)

    monkeypatch.setattr("xpystac._icechunk.xr.open_zarr", spy)
    first, _ = local_repo
    asset = local_asset(
        tmp_path, "application/vnd.icechunk", first, **{"cmip7virt:rectilinear_chunks": True}
    )
    to_xarray(asset)
    assert seen["flag"] is True
    assert not zarr.config.get("array.rectilinear_chunks", False)
