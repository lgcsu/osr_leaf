# Device side of LEAF: the packed gallery, "embedding -> best members", and the rank summary.
# numpy only, so the same code scores on helena (packing) and on the Pi (identifying).
import numpy as np

SCORINGS = ("proto", "nn", "proto+nn")


class Gallery:
    """Everything enrolled, for one model.

    classes  member names, sorted
    protos   one unit-length mean embedding per member         (proto scoring)
    embs     every enrolled embedding, labels its member       (nn scoring)
    """

    def __init__(self, classes, protos, embs, labels):
        self.classes = [str(c) for c in classes]
        self.protos = np.asarray(protos, np.float32)
        self.embs = np.asarray(embs, np.float32)
        self.labels = np.asarray(labels).astype(str)
        column = {member: j for j, member in enumerate(self.classes)}
        self.label_column = np.array([column[label] for label in self.labels])   # gallery row -> member column

    def save(self, path):
        np.savez(path, classes=np.array(self.classes), protos=self.protos, embs=self.embs, labels=self.labels)

    @classmethod
    def load(cls, path):
        saved = np.load(path, allow_pickle=False)
        return cls(saved["classes"], saved["protos"], saved["embs"], saved["labels"])

    def scores(self, emb, scoring="proto"):
        # One score per member, in the order of classes. Unit vectors, so cosine similarity is a dot product.
        if scoring == "proto":
            return self.protos @ emb
        if scoring == "nn":
            best = np.full(len(self.classes), -np.inf, np.float32)
            np.maximum.at(best, self.label_column, self.embs @ emb)     # best image of each member
            return best
        if scoring == "proto+nn":
            # Each standardized over members (z-score), then added: the two run on different scales
            return _standardize(self.scores(emb, "proto")) + _standardize(self.scores(emb, "nn"))
        raise ValueError(f"scoring must be one of {SCORINGS}, got {scoring!r}")

    def top(self, emb, k=5, scoring="proto"):
        # -> ([(member, score), ...] best first, all scores)
        scores = self.scores(emb, scoring)
        order = np.argsort(-scores)[:k]
        return [(self.classes[j], float(scores[j])) for j in order], scores

    def rank_of(self, scores, member):
        # 1 + the number of members scoring strictly higher. None if the member is not enrolled.
        if member not in self.classes:
            return None
        return 1 + int((scores > scores[self.classes.index(member)]).sum())


def _standardize(scores):
    # Same as leaf_pipeline.standardize, for one query
    scores = np.asarray(scores, float)
    return (scores - scores.mean()) / (scores.std() + 1e-9)


def shot_sets(groups, shots, rng):
    # Several photos per identification: each photo with up to (shots - 1) others of its group, drawn at random.
    # Same draws as leaf_pipeline.pool_shots. -> one list of rows per photo, the photo itself first
    rows_of = {}
    for row, group in enumerate(groups):
        rows_of.setdefault(group, []).append(row)
    sets = []
    for row, group in enumerate(groups):
        others = [other for other in rows_of[group] if other != row]
        extra = rng.choice(others, size=min(shots - 1, len(others)), replace=False) if shots > 1 and others else []
        sets.append([row, *(int(other) for other in extra)])
    return sets


def summarize_ranks(ranks):
    # ranks: one per query whose member is enrolled -> Rank-1, Rank-5, MRR
    ranks = np.asarray(ranks, float)
    if len(ranks) == 0:
        return {"queries": 0, "rank1": None, "rank5": None, "mrr": None}
    return {"queries": int(len(ranks)),
            "rank1": float((ranks == 1).mean()),
            "rank5": float((ranks <= 5).mean()),
            "mrr": float((1 / ranks).mean())}
