"""WordPiece chunking and exact cosine retrieval over versioned project guidance."""

import argparse
import json
from dataclasses import asdict, dataclass
from importlib.resources import files
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MIN_SCORE = 0.25


def model_directory() -> Path:
    return Path(snapshot_download(MODEL, revision=REVISION, allow_patterns=["tokenizer.json", "onnx/model.onnx"]))


@dataclass(frozen=True)
class Passage:
    citation: str
    text: str


class Encoder:
    def __init__(self, path: Path):
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        self.splitter = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.splitter.no_padding()
        self.splitter.enable_truncation(max_length=96, stride=16)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(path / "onnx/model.onnx"), options, providers=["CPUExecutionProvider"])

    def passages(self, topic: str, text: str) -> list[Passage]:
        first = self.splitter.encode(text)
        chunks = []
        for i, window in enumerate([first, *first.overflowing]):
            spans = [(a, b) for a, b in window.offsets if b > a]
            if spans:
                chunks.append(Passage(f"{topic}.{i + 1}", text[spans[0][0]:spans[-1][1]]))
        return chunks

    def encode(self, texts: list[str]) -> np.ndarray:
        batch = self.tokenizer.encode_batch(texts)
        mask = np.asarray([e.attention_mask for e in batch], dtype=np.int64)
        inputs = {
            "input_ids": np.asarray([e.ids for e in batch], dtype=np.int64),
            "token_type_ids": np.asarray([e.type_ids for e in batch], dtype=np.int64),
            "attention_mask": mask,
        }
        hidden = self.session.run(None, inputs)[0]
        pooled = (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        return pooled / np.linalg.norm(pooled, axis=1, keepdims=True).clip(min=1e-12)


def corpus(encoder: Encoder) -> list[Passage]:
    source = files("app.knowledge").joinpath("guidance.md").read_text(encoding="utf-8")
    chunks = []
    for section in source.split("## ")[1:]:
        topic, body = section.strip().split("\n", 1)
        chunks.extend(encoder.passages(topic, body))
    return chunks


class LocalIndex:
    def __init__(self, encoder: Encoder):
        self.encoder = encoder
        self.passages = corpus(encoder)
        self.vectors = encoder.encode([p.text for p in self.passages])

    def search(self, query: str, limit: int = 3) -> list[Passage]:
        if not query.strip():
            return []
        scores = self.vectors @ self.encoder.encode([query])[0]
        ranked = np.argsort(-scores, kind="stable")[:max(0, min(limit, 5))]
        return [self.passages[i] for i in ranked if scores[i] >= MIN_SCORE]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    args = parser.parse_args()
    index = LocalIndex(Encoder(model_directory()))
    print(json.dumps([asdict(hit) for hit in index.search(args.query)], indent=2))
