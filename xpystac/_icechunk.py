import warnings
from urllib.parse import unquote, urlparse

import icechunk
import pystac
import xarray as xr

warnings.filterwarnings(
    "ignore",
    message="Numcodecs codecs are not in the Zarr version 3 specification*",
    category=UserWarning,
)


def _s3_scheme_kwargs(storage_scheme: dict) -> dict:
    """Map a storage:schemes entry to the kwargs icechunk's s3 constructors share."""
    scheme_type = storage_scheme["type"]
    if scheme_type == "aws-s3":
        return {"region": storage_scheme["region"]}
    if scheme_type == "custom-s3":
        platform = storage_scheme["platform"]
        if "{bucket}" in platform or "{region}" in platform:
            platform = platform.format(**storage_scheme)
        return {
            "region": storage_scheme.get("region"),
            "endpoint_url": platform,
            "force_path_style": True,
            "allow_http": platform.startswith("http://"),
        }

    raise ValueError(
        f"Unsupported storage scheme type {scheme_type!r}; xpystac currently "
        "supports 'aws-s3', 'custom-s3', and 'local'"
    )


def construct_virtual_containers_config(
    owner: pystac.Collection | pystac.Item, asset: pystac.Asset
):
    # --- Configure icechunk storage for data store
    data_buckets = asset.extra_fields["vrt:hrefs"]

    if len(data_buckets) != 1:
        raise ValueError("Only supports one vrt:href per asset")

    credentials: (
        icechunk.AnyS3Credential
        | icechunk.AnyGcsCredential
        | icechunk.AnyAzureCredential
        | icechunk.Credentials.LocalFileSystemAccess
        | icechunk.Credentials.HttpAccess
        | None
    ) = None

    data_asset = owner.assets[data_buckets[0]["key"]]
    data_href = data_asset.get_absolute_href() or data_asset.href

    data_storage_refs = data_asset.extra_fields["storage:refs"]
    if len(data_storage_refs) != 1:
        raise ValueError("Only supports one storage:ref per data asset")

    if isinstance(owner, pystac.Item):
        fields = owner.properties
    else:
        fields = owner.extra_fields
    data_storage_scheme = fields["storage:schemes"].get(data_storage_refs[0])
    data_scheme_type = data_storage_scheme["type"]

    if data_scheme_type in {"aws-s3", "custom-s3"}:
        data_scheme_kwargs = _s3_scheme_kwargs(data_storage_scheme)
        data_anonymous = data_storage_scheme.get("anonymous", False)

        config = icechunk.RepositoryConfig.default()
        config.set_virtual_chunk_container(
            icechunk.VirtualChunkContainer(
                data_href,
                icechunk.s3_store(
                    s3_compatible=(data_storage_scheme["type"] == "custom-s3"),
                    **data_scheme_kwargs,
                ),
            )
        )
        if data_anonymous:
            credentials = icechunk.s3_anonymous_credentials()
        else:
            credentials = icechunk.s3_from_env_credentials()
    elif data_storage_scheme["type"] == "ms-azure":
        data_account = data_storage_scheme["account"]

        config = icechunk.RepositoryConfig.default()
        config.set_virtual_chunk_container(
            icechunk.VirtualChunkContainer(
                url_prefix=data_href,
                store=icechunk.storage.azure_store(account=data_account),
            )
        )
        credentials = icechunk.azure_from_env_credentials()
    elif data_scheme_type == "local":
        path = unquote(urlparse(data_href).path)
        config = icechunk.RepositoryConfig.default()
        config.set_virtual_chunk_container(
            icechunk.VirtualChunkContainer(
                data_href,
                icechunk.local_filesystem_store(path),
            )
        )
        # icechunk>=2 expects an explicit no-auth sentinel instead of None
        credentials = getattr(icechunk.credentials, "LocalFileSystemAccess", None)
    else:
        raise ValueError(
            "Only S3, S3-compatible, Azure, and local storage are currently supported"
        )

    virtual_credentials = icechunk.containers_credentials({data_href: credentials})
    return config, virtual_credentials


def _extension_storage(asset: pystac.Asset):
    """Repository storage from the asset href and the optional ``icechunk:storage``."""
    href = asset.get_absolute_href() or asset.href
    scheme = urlparse(href).scheme
    options = asset.extra_fields.get("icechunk:storage", {})
    if scheme in ("http", "https"):
        # icechunk rejects a trailing slash on http storage
        return icechunk.http_storage(href.rstrip("/"))
    if scheme == "s3":
        # the catalog picks the endpoint, so ambient credentials are never sent;
        # credentialed stores go through storage:schemes
        if not options.get("anonymous"):
            raise ValueError(
                f"{href}: icechunk:storage must set anonymous: true; use "
                "storage:schemes for stores that need credentials"
            )
        bucket, _, prefix = href.removeprefix("s3://").partition("/")
        return icechunk.s3_storage(
            bucket=bucket,
            prefix=prefix.rstrip("/"),
            region=options.get("region"),
            endpoint_url=options.get("endpoint_url"),
            force_path_style=options.get("force_path_style", False),
            allow_http=(options.get("endpoint_url") or "").startswith("http://"),
            anonymous=True,
            from_env=False,
        )
    if scheme in ("file", ""):
        return icechunk.local_filesystem_storage(unquote(urlparse(href).path))
    raise ValueError(f"Unsupported icechunk href scheme {scheme!r} in {href!r}")


def _extension_containers(asset: pystac.Asset):
    """Repository config and credentials for ``icechunk:virtual_chunk_containers``.

    Only the prefixes the asset lists are authorized; the catalog is trusted.
    """
    config = icechunk.RepositoryConfig.default()
    credentials = {}
    href = asset.get_absolute_href() or asset.href
    repo_is_local = urlparse(href).scheme in ("file", "")
    for container in asset.extra_fields.get("icechunk:virtual_chunk_containers", []):
        prefix = container["url_prefix"]
        creds = container.get("credentials", {})
        kind = creds.get("type") or urlparse(prefix).scheme
        if kind in ("http", "https"):
            store, cred = icechunk.http_store(), icechunk.credentials.HttpAccess
        elif kind == "s3":
            if not creds.get("anonymous"):
                raise ValueError(
                    f"container {prefix}: only anonymous s3 containers are read "
                    "from icechunk fields; use storage:schemes for credentials"
                )
            store = icechunk.s3_store(
                region=creds.get("region"), endpoint_url=creds.get("endpoint_url")
            )
            cred = icechunk.s3_anonymous_credentials()
        elif kind in ("local", "file"):
            # a remote catalog must not authorize local paths
            if not repo_is_local:
                raise ValueError(f"container {prefix}: local container on a remote repo")
            store = icechunk.local_filesystem_store(unquote(urlparse(prefix).path))
            cred = getattr(icechunk.credentials, "LocalFileSystemAccess", None)
        else:
            raise ValueError(f"Unsupported virtual chunk container type {kind!r}")
        config.set_virtual_chunk_container(icechunk.VirtualChunkContainer(prefix, store))
        credentials[prefix] = cred
    return config, icechunk.containers_credentials(credentials)


def _extension_session_kwargs(asset: pystac.Asset) -> dict:
    """``icechunk:snapshot_id`` wins over ``icechunk:tag`` over ``icechunk:branch``."""
    for key in ("snapshot_id", "tag", "branch"):
        if value := asset.extra_fields.get(f"icechunk:{key}"):
            return {key: value}
    return {"branch": "main"}


def read_icechunk_extension(asset: pystac.Asset) -> xr.Dataset:
    """Read an asset described by the icechunk fields alone (no ``storage:*``)."""
    config, credentials = _extension_containers(asset)
    repo = icechunk.Repository.open(
        storage=_extension_storage(asset),
        config=config,
        authorize_virtual_chunk_access=credentials,
    )
    session = repo.readonly_session(**_extension_session_kwargs(asset))
    return xr.open_zarr(session.store, zarr_format=3, consolidated=False)


def read_icechunk(asset: pystac.Asset) -> xr.Dataset:
    """Read a icechunk asset

    An asset without ``storage:refs`` is read from its icechunk fields
    (``icechunk:snapshot_id``, ``icechunk:virtual_chunk_containers``,
    ``icechunk:storage``) and its href; see ``read_icechunk_extension``.

    The asset's parent must contain:
     * "storage:schemes" where at least one key matches "storage:ref" in the asset

    For virtual assets the parent must contain:
     * another asset that matches the key in the primary asset's ["vrt:hrefs"] list
    """
    if "storage:refs" not in asset.extra_fields:
        return read_icechunk_extension(asset)

    # --- Get storage schemes off the parent
    owner = asset.owner
    if isinstance(owner, pystac.Item):
        fields = owner.properties
    elif isinstance(owner, pystac.Collection):
        fields = owner.extra_fields
    else:
        raise ValueError("Asset must have an owner when reading icechunk.")

    storage_schemes = fields["storage:schemes"]

    # --- Create icechunk storage from asset fields
    storage_refs = asset.extra_fields["storage:refs"]
    if len(storage_refs) != 1:
        raise ValueError("Only supports one storage:ref per asset")

    storage_scheme = storage_schemes.get(storage_refs[0])
    scheme_type = storage_scheme["type"]

    if scheme_type in {"aws-s3", "custom-s3"}:
        scheme_kwargs = _s3_scheme_kwargs(storage_scheme)

        bucket = storage_scheme["bucket"]
        anonymous = storage_scheme.get("anonymous", False)
        prefix = asset.href.split(f"{bucket}/")[1]

        storage = icechunk.s3_storage(
            bucket=bucket,
            prefix=prefix,
            anonymous=anonymous,
            from_env=not anonymous,
            **scheme_kwargs,
        )
    elif storage_scheme["type"] == "ms-azure":
        account = storage_scheme["account"]
        container = storage_scheme["container"]
        prefix = asset.href.split(f"{container}/")[1]

        storage = icechunk.azure_storage(
            account=account,
            container=container,
            prefix=prefix,
            from_env=True,
        )
    elif scheme_type == "local":
        # Resolve relative hrefs against the owner's self href
        href = asset.get_absolute_href() or asset.href
        path = unquote(urlparse(href).path)
        storage = icechunk.local_filesystem_storage(path=path)
    else:
        raise ValueError(
            "Only S3, S3-compatible, Azure, and local storage are currently supported"
        )

    if "virtual" in (asset.roles or []):
        config, virtual_credentials = construct_virtual_containers_config(owner, asset)
        repo_kwargs = dict(
            config=config, authorize_virtual_chunk_access=virtual_credentials
        )
    else:
        repo_kwargs = dict(config=icechunk.RepositoryConfig.default())

    repo = icechunk.Repository.open(storage=storage, **repo_kwargs)

    # --- Open icechunk session at a particular branch/tag/snapshot
    if version := asset.extra_fields.get("version"):
        if version in repo.list_branches():
            session_kwargs = {"branch": version}
        elif version in repo.list_tags():
            session_kwargs = {"tag": version}
        else:
            session_kwargs = {"snapshot_id": version}
    else:
        session_kwargs = {"branch": "main"}

    session = repo.readonly_session(**session_kwargs)

    return xr.open_zarr(session.store, zarr_format=3, consolidated=False)
