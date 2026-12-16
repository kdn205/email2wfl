"""Small in-memory Okapi BM25 index for the bounded mock Jira corpus."""
import math
from collections import Counter


class BM25Okapi:
    def __init__(self, corpus, k1=1.5, b=.75):
        self.documents = [Counter(document) for document in corpus]
        self.lengths = [sum(document.values()) for document in self.documents]
        self.average_length = sum(self.lengths) / max(1, len(corpus))
        self.k1, self.b = k1, b
        frequencies = Counter(term for document in self.documents for term in document)
        self.idf = {term: math.log(1 + (len(corpus) - count + .5) / (count + .5))
                    for term, count in frequencies.items()}

    def get_scores(self, query):
        scores = []
        for document, length in zip(self.documents, self.lengths, strict=True):
            norm = self.k1 * (1 - self.b + self.b * length / max(1e-12, self.average_length))
            score = sum(self.idf.get(term, 0) * document[term] * (self.k1 + 1) /
                        (document[term] + norm) for term in query if document[term])
            scores.append(score)
        return scores
