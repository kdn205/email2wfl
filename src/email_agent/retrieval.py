import re
import json
from datetime import datetime

import numpy as np
from .bm25 import BM25Okapi

from .schemas import Candidate, Duplicates


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def historical_corpus(jira, email):
    cutoff = timestamp(email.retrieval_cutoff or email.date)
    return [i for i in jira.all() if i['issue_key'] != email.source_issue_key and
            timestamp(i['created_at']) < cutoff]


def issue_text(issue):
    description = issue.get('description', '')
    return issue['summary'] + '\n' + (description if isinstance(description, str) else json.dumps(description))


class Retriever:
    def __init__(self, settings, config, jira):
        self.settings, self.config, self.jira = settings, config, jira
        self.encoder = self.reranker = None

    def search(self, query, email):
        # Source issue and all later issues MUST be absent from benchmark corpus.
        issues = historical_corpus(self.jira, email)
        if not issues:
            return Duplicates(duplicate_flag="FALSE")
        docs = [issue_text(i) for i in issues]
        bm25 = BM25Okapi([tokens(d) or ["_empty"] for d in docs])
        scores = np.asarray(bm25.get_scores(tokens(query)))
        sparse_order = np.argsort(-scores).tolist()
        if self.settings.runtime_mode == "demo":
            # Bounded lexical overlap, intentionally demo-only; not BM25 calibrated scores.
            q = set(tokens(query))
            ranked = sorted(enumerate(docs), key=lambda d: -len(q & set(tokens(d[1]))))[:5]
            candidates = [Candidate(issue_key=issues[i]["issue_key"], summary=issues[i]["summary"],
                                    score=len(q & set(tokens(d))) / max(1, len(q))) for i, d in ranked]
        elif self.settings.retrieval_backend == "hybrid":
            from sentence_transformers import CrossEncoder, SentenceTransformer
            if self.encoder is None:
                self.encoder = SentenceTransformer(self.config.embedding_model)
                self.reranker = CrossEncoder(self.config.reranker_model)
            embeddings = self.encoder.encode(docs, normalize_embeddings=True)
            vector = self.encoder.encode(["Represent this sentence for searching relevant passages: " + query],
                                         normalize_embeddings=True)[0]
            dense_order = np.argsort(-(embeddings @ vector)).tolist()
            rrf = dict.fromkeys(range(len(issues)), 0.0)
            for order in (sparse_order, dense_order):
                for rank, idx in enumerate(order):
                    rrf[idx] += 1 / (60 + rank + 1)
            top = sorted(rrf, key=rrf.get, reverse=True)[:20]
            # Force identity then sigmoid, avoiding version-dependent activation defaults.
            import torch
            logits = np.asarray(self.reranker.predict([[query, docs[i]] for i in top],
                                                       activation_fn=torch.nn.Identity())).reshape(-1)
            probabilities = 1 / (1 + np.exp(-np.clip(logits, -40, 40)))
            order = np.argsort(-probabilities)[:5]
            candidates = [Candidate(issue_key=issues[top[j]]["issue_key"],
                                    summary=issues[top[j]]["summary"], score=float(probabilities[j])) for j in order]
        else:
            raise ValueError("Runtime requires hybrid retrieval; BM25-only is an evaluation baseline")
        candidates.sort(key=lambda c: -c.score)
        top_score = candidates[0].score if candidates else 0.0
        return Duplicates(candidates=candidates, top_score=top_score,
                          duplicate_flag="TRUE" if top_score >= self.config.duplicate_threshold else "FALSE")
