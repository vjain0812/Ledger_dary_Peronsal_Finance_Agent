"""Persistent passage index. Community uses an exact scan; Atlas uses its vector index."""

import hashlib
import json
import os
from dataclasses import astuple

from pymongo import MongoClient
from pymongo.operations import SearchIndexModel

from app.knowledge.retrieval import MIN_SCORE, REVISION, Encoder, Passage, corpus

INDEX_NAME = "minilm_cosine_v1"


def connect():
    return MongoClient(os.environ["MONGODB_URI"], serverSelectionTimeoutMS=5000, timeoutMS=15000)


def collection_for(client):
    return client.get_default_database("ledger_knowledge")["passages"]


def atlas_index_definition():
    return SearchIndexModel(name=INDEX_NAME, type="vectorSearch", definition={
        "fields": [
            {"type": "vector", "path": "embedding", "numDimensions": 384, "similarity": "cosine"},
            {"type": "filter", "path": "release"},
        ]
    })


class MongoIndex:
    def __init__(self, encoder: Encoder, collection, *, atlas: bool = False):
        self.encoder = encoder
        self.collection = collection
        self.atlas = atlas
        passages = corpus(encoder)
        manifest = [REVISION, "mean-pool-l2-v1", [astuple(p) for p in passages]]
        self.release = hashlib.sha256(json.dumps(manifest).encode()).hexdigest()
        collection.create_index("release")
        existing = set(collection.distinct("citation", {"release": self.release}))
        missing = [p for p in passages if p.citation not in existing]
        if missing:
            vectors = encoder.encode([p.text for p in missing])
            for p, v in zip(missing, vectors, strict=True):
                collection.update_one(
                    {"_id": f"{self.release}/{p.citation}"},
                    {"$setOnInsert": {"release": self.release, "citation": p.citation,
                                      "text": p.text, "embedding": v.tolist()}},
                    upsert=True,
                )
        if atlas and not any(i.get("queryable") for i in collection.list_search_indexes(INDEX_NAME)):
            raise RuntimeError("Provision the Atlas vector index and wait until it is queryable.")

    def search(self, query: str, limit: int = 3) -> list[Passage]:
        limit = min(limit, 5)
        if not query.strip() or limit < 1:
            return []
        vector = self.encoder.encode([query])[0].tolist()
        release = {"release": self.release}
        if self.atlas:
            pipeline = [
                {"$vectorSearch": {"index": INDEX_NAME, "path": "embedding", "queryVector": vector,
                                   "filter": release, "numCandidates": 100, "limit": limit}},
                {"$set": {"score": {"$meta": "vectorSearchScore"}}},
                {"$match": {"score": {"$gte": (1 + MIN_SCORE) / 2}}},
            ]
        else:
            # Normalized vectors have cosine similarity equal to their dot product.
            dot_product = {"$reduce": {
                "input": {"$zip": {"inputs": ["$embedding", {"$literal": vector}]}},
                "initialValue": 0,
                "in": {"$add": ["$$value", {"$multiply": [
                    {"$arrayElemAt": ["$$this", 0]}, {"$arrayElemAt": ["$$this", 1]},
                ]}]},
            }}
            pipeline = [
                {"$match": release}, {"$set": {"score": dot_product}},
                {"$match": {"score": {"$gte": MIN_SCORE}}},
                {"$sort": {"score": -1, "citation": 1}}, {"$limit": limit},
            ]
        pipeline.append({"$project": {"_id": 0, "citation": 1, "text": 1}})
        return [Passage(**row) for row in self.collection.aggregate(pipeline)]


if __name__ == "__main__":
    # Run with a deployment identity allowed to manage Atlas Search indexes.
    with connect() as client:
        collection = collection_for(client)
        if collection.name not in collection.database.list_collection_names():
            collection.database.create_collection(collection.name)
        if not list(collection.list_search_indexes(INDEX_NAME)):
            collection.create_search_index(atlas_index_definition())
        print(f"Check Atlas for {INDEX_NAME} to become queryable before starting the MCP service.")
