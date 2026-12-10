import os
import uuid
from unittest.mock import MagicMock

import numpy as np
import pytest
from pymongo import MongoClient

from app.knowledge.mongo import INDEX_NAME, MongoIndex, atlas_index_definition
from app.knowledge.retrieval import Encoder, LocalIndex, model_directory


def test_atlas_query_matches_index_and_score_scale():
    index = MongoIndex.__new__(MongoIndex)
    index.collection = MagicMock()
    index.encoder = MagicMock()
    index.encoder.encode.return_value = np.zeros((1, 384))
    index.release, index.atlas = "current", True
    index.search("rainy day bills")
    pipeline = index.collection.aggregate.call_args.args[0]
    search = pipeline[0]["$vectorSearch"]
    assert search["filter"] == {"release": "current"}
    assert search["index"] == atlas_index_definition().document["name"] == INDEX_NAME
    assert len(search["queryVector"]) == 384
    assert pipeline[2]["$match"]["score"]["$gte"] == 0.625


@pytest.mark.skipif(not os.getenv("TEST_MONGODB_URI"), reason="requires MongoDB and cached MiniLM")
def test_persisted_vectors_match_local_and_resume_ingestion():
    with MongoClient(os.environ["TEST_MONGODB_URI"], timeoutMS=5000) as client:
        coll = client["ledger_integration"]["passages_" + uuid.uuid4().hex]
        try:
            encoder = Encoder(model_directory())
            local = LocalIndex(encoder)
            mongo = MongoIndex(encoder, coll)
            assert coll.count_documents({}) == len(local.passages)
            # Simulate an interrupted seed, then restart against the same collection.
            coll.delete_one({"citation": "emergency_fund.1"})
            reopened = MongoIndex(encoder, coll)
            assert reopened.release == mongo.release
            assert coll.count_documents({}) == len(local.passages)
            for query in ["income disruption", "credit card rewards", "budget limit", "pay frequency"]:
                assert reopened.search(query) == local.search(query)
        finally:
            coll.drop()
