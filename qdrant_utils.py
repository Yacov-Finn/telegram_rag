import os
import json
import numpy as np
from typing import List, Dict, Any, Iterable
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct


def get_qdrant_client() -> QdrantClient:
    load_dotenv()
    url = os.getenv("QDRANT_URL")
    api_key = os.getenv("QDRANT_API_KEY")
    if not url:
        raise RuntimeError("QDRANT_URL not set in environment/.env")
    return QdrantClient(url=url, api_key=api_key)


def ensure_collection(client: QdrantClient, collection: str, dim: int, recreate: bool = False):
    if recreate:
        client.recreate_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=int(dim), distance=Distance.COSINE),
        )
        return
    try:
        client.get_collection(collection)
    except Exception:
        client.recreate_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=int(dim), distance=Distance.COSINE),
        )


def iter_points(X: np.ndarray, records: List[Dict[str, Any]]) -> Iterable[PointStruct]:
    for i, (vec, rec) in enumerate(zip(X, records)):
        pid = rec.get("data_id")
        if pid is None or (isinstance(pid, str) and not pid.strip()):
            pid = i + 1
        payload = {
            "data_id": rec.get("data_id"),
            "data_url": rec.get("data_url"),
            "data_text": rec.get("data_text"),
            "source_title": rec.get("source_title"),
            "source_region_title": rec.get("source_region_title"),
            "data_topics": rec.get("data_topics"),
            "data_keywords": rec.get("data_keywords"),
            "hashtags": rec.get("hashtags"),
            "timestamp": rec.get("timestamp"),
        }
        yield PointStruct(id=pid, vector=np.asarray(vec, dtype=np.float32).tolist(), payload=payload)


def upload_index(client: QdrantClient, collection: str, index_dir: str = "index", batch_size: int = 512):
    X = np.load(os.path.join(index_dir, "embeddings.npy"))
    with open(os.path.join(index_dir, "records.json"), "r", encoding="utf-8") as f:
        records = json.load(f)
    dim = int(X.shape[1])
    ensure_collection(client, collection, dim, recreate=False)
    batch: List[PointStruct] = []
    count = 0
    for p in iter_points(X, records):
        batch.append(p)
        if len(batch) >= batch_size:
            client.upsert(collection_name=collection, points=batch)
            count += len(batch)
            batch = []
    if batch:
        client.upsert(collection_name=collection, points=batch)
        count += len(batch)
    return {"uploaded": count, "dim": dim, "collection": collection}


def search(client: QdrantClient, collection: str, query_vector: List[float], top_k: int = 5):
    res = client.query_points(
        collection_name=collection,
        query=query_vector,
        limit=top_k,
        with_payload=True,
    )
    hits = []
    for r in res.points:
        payload = r.payload or {}
        hits.append((float(r.score), payload))
    return hits
