import hashlib
import json
import re
import uuid
from collections import Counter
from datetime import date
from time import sleep

from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.config import EMBEDDING, QDRANT_URL, RERANK, ROOT
from app.observability import finish, observe

WIKI = ROOT / "wiki"
TOKEN = re.compile(r"[a-zа-я0-9]{2,}", re.I)


def read_wiki():
    records = []
    for path in sorted(WIKI.glob("*.md")):
        header, body = path.read_text(encoding="utf-8").split("\n\n", 1)
        meta = json.loads(header)
        for number, paragraph in enumerate(body.strip().split("\n\n"), 1):
            if paragraph.startswith("#"):
                continue
            records.append({
                **meta, "source_id": f"{meta['id']}:{number}",
                "url": f"/wiki/{meta['id']}.md", "text": paragraph,
                "from_day": date.fromisoformat(meta["valid_from"]).toordinal(),
                "to_day": date.fromisoformat(meta["valid_to"]).toordinal(),
            })
    if not records:
        raise ValueError("Корпус Wiki пуст.")
    return records


def sparse(text):
    counts = Counter(
        int.from_bytes(hashlib.blake2s(word[:5].encode(), digest_size=4).digest(), "big")
        for word in TOKEN.findall(text.casefold().replace("ё", "е"))
    )
    indices = sorted(counts)
    return models.SparseVector(indices=indices, values=[float(counts[key]) for key in indices])


class Retriever:
    def __init__(self):
        self.db = QdrantClient(url=QDRANT_URL, timeout=15, trust_env=False)
        self.rows = read_wiki()
        version_data = json.dumps([EMBEDDING, self.rows], ensure_ascii=False, sort_keys=True)
        self.collection = "hr_" + hashlib.sha256(version_data.encode()).hexdigest()[:16]
        self.encoder = SentenceTransformer(EMBEDDING, device="cpu")
        self.reranker = CrossEncoder(RERANK, device="cpu", max_length=384)
        self.index()

    def index(self):
        for attempt in range(20):
            try:
                present = self.db.collection_exists(self.collection)
                break
            except Exception:
                if attempt == 19:
                    raise
                sleep(2)
        if present and self.db.count(self.collection, exact=True).count == len(self.rows):
            return
        if not present:
            self.db.create_collection(
                collection_name=self.collection,
                vectors_config={
                    "dense": models.VectorParams(
                        size=self.encoder.get_sentence_embedding_dimension(), distance=models.Distance.COSINE,
                    ),
                },
                sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
            )
        passages = [row["title"] + "\n" + row["text"] for row in self.rows]
        vectors = self.encoder.encode(["passage: " + p for p in passages], normalize_embeddings=True)
        self.db.upsert(self.collection, wait=True, points=[
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, row["source_id"])), payload=row,
                vector={"dense": vector.tolist(), "sparse": sparse(passage)},
            )
            for row, vector, passage in zip(self.rows, vectors, passages, strict=True)
        ])

    def search(self, query, on_date, topic, *, expanded=False):
        day = on_date.toordinal()
        must = [
            models.FieldCondition(key="from_day", range=models.Range(lte=day)),
            models.FieldCondition(key="to_day", range=models.Range(gt=day)),
        ]
        if topic:
            must.append(models.FieldCondition(key="topic", match=models.MatchValue(value=topic)))
        filters = models.Filter(must=must)
        k = 16 if expanded else 10
        with observe("qdrant-hybrid", data={"candidate_k": k}) as span:
            vector = self.encoder.encode("query: " + query, normalize_embeddings=True).tolist()
            branches = [models.Prefetch(query=vector, using="dense", filter=filters, limit=k)]
            lexical = sparse(query)
            if lexical.indices:
                branches.append(models.Prefetch(query=lexical, using="sparse", filter=filters, limit=k))
            hits = self.db.query_points(
                self.collection, prefetch=branches, query=models.FusionQuery(fusion=models.Fusion.RRF),
                query_filter=filters, limit=k, with_payload=True,
            ).points
            rows = [point.payload for point in hits if point.payload]
            finish(span, [row["source_id"] for row in rows])
        if not rows:
            return []
        with observe("cross-encoder-rerank", data={"candidates": len(rows)}) as span:
            scores = self.reranker.predict([(query, row["title"] + "\n" + row["text"]) for row in rows])
            result = [
                row for _, row in sorted(zip(scores, rows, strict=True), key=lambda pair: -float(pair[0]))
            ][:5]
            finish(span, [row["source_id"] for row in result])
            return result
