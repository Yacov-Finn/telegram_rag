import argparse
import os
import numpy as np
from qdrant_utils import get_qdrant_client, ensure_collection, upload_index


def main():
    ap = argparse.ArgumentParser(description="Upload local index to Qdrant")
    ap.add_argument("--index-dir", default="index", help="Path to local index dir")
    ap.add_argument("--collection", default="telegram_posts", help="Qdrant collection name")
    ap.add_argument("--recreate", action="store_true", help="Recreate collection before upload")
    ap.add_argument("--batch-size", type=int, default=512, help="Upsert batch size")
    args = ap.parse_args()

    client = get_qdrant_client()
    # Ensure collection with correct dim
    X = np.load(os.path.join(args.index_dir, "embeddings.npy"))
    ensure_collection(client, args.collection, int(X.shape[1]), recreate=args.recreate)

    stats = upload_index(client, args.collection, index_dir=args.index_dir, batch_size=args.batch_size)
    print(
        f"Uploaded {stats['uploaded']} vectors to collection '{stats['collection']}' (dim={stats['dim']})."
    )


if __name__ == "__main__":
    main()
