from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from .core import EXPECTED_VECTOR_SPACE, Node


def get_client(library_dir: Path):
    try:
        import chromadb
    except ImportError as error:
        raise RuntimeError("chromadb is required. Run: pip install -r requirements.txt") from error
    library_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(library_dir))


def collection_names(client) -> set[str]:
    return {
        item.name if hasattr(item, "name") else str(item)
        for item in client.list_collections()
    }


def create_cosine_collection(client, name: str):
    """Use current Chroma configuration with a legacy-compatible fallback."""
    try:
        return client.create_collection(
            name=name,
            metadata={"vector_space": EXPECTED_VECTOR_SPACE},
            configuration={"hnsw": {"space": EXPECTED_VECTOR_SPACE}},
        )
    except TypeError:
        return client.create_collection(
            name=name,
            metadata={
                "vector_space": EXPECTED_VECTOR_SPACE,
                "hnsw:space": EXPECTED_VECTOR_SPACE,
            },
        )


def get_collection(library_dir: Path, name: str, create: bool = False):
    client = get_client(library_dir)
    names = collection_names(client)
    if name not in names:
        if not create:
            raise RuntimeError(
                f"Collection '{name}' does not exist in {library_dir}. Run ingest first."
            )
        collection = create_cosine_collection(client, name)
    else:
        collection = client.get_collection(name=name)
    validate_cosine_collection(collection)
    return collection


def validate_cosine_collection(collection) -> None:
    metadata = collection.metadata or {}
    recorded = metadata.get("vector_space") or metadata.get("hnsw:space")
    if recorded != EXPECTED_VECTOR_SPACE:
        raise RuntimeError(
            f"Collection '{collection.name}' is not recorded as cosine space. "
            "Rebuild it with this version before querying."
        )


def manifest_path(library_dir: Path, collection_name: str) -> Path:
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", collection_name).strip("._") or "collection"
    return library_dir / f"manifest.{safe_name}.json"


def load_manifest(library_dir: Path, collection_name: str) -> Dict[str, Any]:
    path = manifest_path(library_dir, collection_name)
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RuntimeError(f"Invalid library manifest: {path}") from error
    if not isinstance(payload, dict):
        raise RuntimeError(f"Library manifest must contain a JSON object: {path}")
    return payload


def save_manifest(library_dir: Path, collection_name: str, manifest: Dict[str, Any]) -> None:
    library_dir.mkdir(parents=True, exist_ok=True)
    path = manifest_path(library_dir, collection_name)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)


def upsert_nodes(collection, nodes: Sequence[Node], embeddings: np.ndarray, batch_size: int = 256) -> None:
    if len(nodes) != len(embeddings):
        raise ValueError("Every node must have exactly one embedding.")
    for start in range(0, len(nodes), batch_size):
        batch = nodes[start:start + batch_size]
        end = start + len(batch)
        collection.upsert(
            ids=[node.id for node in batch],
            documents=[node.text for node in batch],
            embeddings=np.asarray(embeddings[start:end], dtype=np.float32).tolist(),
            metadatas=[node.metadata() for node in batch],
        )


def verify_ids(collection, ids: Iterable[str], batch_size: int = 256) -> None:
    expected = set(ids)
    ordered = sorted(expected)
    found: set[str] = set()
    for start in range(0, len(ordered), batch_size):
        result = collection.get(ids=ordered[start:start + batch_size], include=[])
        found.update(result.get("ids") or [])
    missing = expected - found
    if missing:
        raise RuntimeError(f"Index verification failed: {len(missing)} nodes are missing.")


def replace_collection_transactionally(
    library_dir: Path,
    collection_name: str,
    node_batches: Iterable[tuple[Sequence[Node], np.ndarray]],
    manifest: Dict[str, Any],
) -> None:
    """Build a staging collection, then swap names while preserving rollback."""
    client = get_client(library_dir)
    suffix = uuid.uuid4().hex[:10]
    staging_name = f"{collection_name}__staging__{suffix}"
    backup_name = f"{collection_name}__backup__{suffix}"
    staging = create_cosine_collection(client, staging_name)
    all_ids: List[str] = []
    try:
        for nodes, embeddings in node_batches:
            upsert_nodes(staging, nodes, embeddings)
            all_ids.extend(node.id for node in nodes)
        if not all_ids:
            raise RuntimeError("No hierarchy nodes were produced.")
        verify_ids(staging, all_ids)
    except BaseException:
        if staging_name in collection_names(client):
            client.delete_collection(staging_name)
        raise

    names = collection_names(client)
    old_exists = collection_name in names
    old_renamed = False
    staging_renamed = False
    try:
        if old_exists:
            client.get_collection(collection_name).modify(name=backup_name)
            old_renamed = True
        client.get_collection(staging_name).modify(name=collection_name)
        staging_renamed = True
        save_manifest(library_dir, collection_name, manifest)
        if old_renamed:
            try:
                client.delete_collection(backup_name)
            except Exception as cleanup_error:
                # The new collection and manifest are already committed. A
                # leftover backup is recoverable and must not trigger a swap
                # back to the old index with the new manifest still present.
                print(
                    f"Warning: the rebuilt collection is active, but backup cleanup failed: "
                    f"{cleanup_error}. Backup collection: {backup_name}"
                )
    except BaseException as error:
        try:
            names = collection_names(client)
            if staging_renamed and collection_name in names:
                client.get_collection(collection_name).modify(name=staging_name)
            names = collection_names(client)
            if old_renamed and backup_name in names:
                client.get_collection(backup_name).modify(name=collection_name)
            names = collection_names(client)
            if staging_name in names:
                client.delete_collection(staging_name)
        except BaseException as rollback_error:
            raise RuntimeError(
                "Collection replacement and rollback both failed. Inspect staging/backup collections."
            ) from rollback_error
        raise RuntimeError("Collection replacement failed; the previous collection was restored.") from error


def fetch_rows(collection, ids: Sequence[str], include_embeddings: bool = False) -> Dict[str, Dict[str, Any]]:
    if not ids:
        return {}
    include = ["documents", "metadatas"]
    if include_embeddings:
        include.append("embeddings")
    result = collection.get(ids=list(dict.fromkeys(ids)), include=include)
    embeddings = result.get("embeddings")
    if embeddings is None:
        embeddings = [None] * len(result.get("ids") or [])
    return {
        node_id: {
            "document": document,
            "metadata": metadata,
            "embedding": embedding,
        }
        for node_id, document, metadata, embedding in zip(
            result.get("ids") or [],
            result.get("documents") or [],
            result.get("metadatas") or [],
            embeddings,
        )
    }
