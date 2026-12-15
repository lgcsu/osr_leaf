# The model-independent part of LEAF: croppers, cached embedding of a catalogue, identity grouping, scoring.
#
#   image key --load_variant--> image --cropper--> crop --extractor--> unit vector --member scores--> ranked classes
#
# A cropper is  f(img, key) -> PIL image.   An extractor is  f(crop) -> unit-length vector.
import numpy as np
import pandas as pd

import leaf_cache as lc
import leaf_data as ld


# ----- Croppers -----

def crop_whole(img, key):
    return img


def box_cropper(boxes):
    # boxes: {image key: [x1, y1, x2, y2] or None}, in the pixel coordinates of the variant being cropped
    def crop(img, key):
        box = boxes.get(key)
        if box is None:
            return img                      # nothing detected: fall back to the whole image
        x1, y1, x2, y2 = box
        return img.crop((int(x1), int(y1), int(np.ceil(x2)), int(np.ceil(y2))))
    return crop


def cached_boxes(name, keys, detect, max_side=ld.MAX_SIDE, adjust="none", recompute=False):
    # Run a detector once per image and remember its best box. detect(img) -> [x1, y1, x2, y2] or None.
    # The cache name carries the variant tag because boxes are only valid for that image size.
    cache = lc.JsonCache("boxes", f"{name}__{ld.variant_tag(max_side, adjust)}")
    found = cache.get(list(keys), lambda k: detect(ld.load_variant(k, max_side, adjust)), recompute)
    return dict(zip(keys, found))


# ----- Embedding a set of images, with caching -----

def embed_keys(keys, extractor_name, extractor, cropper_name="whole", cropper=crop_whole,
               max_side=ld.MAX_SIDE, adjust="none", loader=None, recompute=False):
    # One embedding per image key, cached at data/cache/embeddings/<extractor>__<cropper>__<variant>.npz.
    # The three names ARE the cache key: change what one of them does, change its name (or recompute=True).
    # loader(key) -> image overrides how a key is opened (used for augmented copies).
    loader = loader or (lambda k: ld.load_variant(k, max_side, adjust))
    cache = lc.EmbeddingCache(f"{extractor_name}__{cropper_name}__{ld.variant_tag(max_side, adjust)}")
    return cache.get(list(keys), lambda k: extractor(cropper(loader(k), k)), recompute)


class Lazy:
    # Wraps "make the extractor" so the model is only loaded if some embedding is actually missing
    # from the cache: Lazy(lambda: load_big_model())
    def __init__(self, make):
        self.make, self.obj = make, None

    def __call__(self, crop):
        if self.obj is None:
            self.obj = self.make()
        return self.obj(crop)


def score_extractor(cat, extractor_name, extractor, croppers, max_side=ld.MAX_SIDE, adjust="none", **eval_kwargs):
    # One row of metrics per cropper, for one extractor. croppers: {name: cropper}
    rows = {}
    for cropper_name, cropper in croppers.items():
        embs = embed_keys(cat.path, extractor_name, extractor, cropper_name, cropper, max_side, adjust)
        rows[(extractor_name, cropper_name)] = evaluate(cat, embs, **eval_kwargs)
    return pd.DataFrame(rows).T


# ----- Identity grouping -----

def prototypes(embs, labels):
    # One unit-length prototype per class: the mean of that class's embeddings
    embs, labels = np.asarray(embs), np.asarray(labels)
    classes = sorted(set(labels))
    protos = np.stack([embs[labels == c].mean(axis=0) for c in classes])
    protos /= np.linalg.norm(protos, axis=1, keepdims=True) + 1e-9
    return classes, protos


def identify(emb, classes, protos, top_k=5, sim_thresh=0.5):
    # Unit vectors, so cosine similarity is a dot product. known=False means "below the cutoff: unknown".
    sims = protos @ emb
    order = sims.argsort()[::-1][:top_k]
    ranked = [(classes[i], float(sims[i])) for i in order]
    return ranked, bool(sims[order[0]] >= sim_thresh)


# ----- Member scores: two ways to compare a query with an enrolled member -----
#
#   proto   s(q, m) = e_q . mu_m / |mu_m|        mu_m = mean of member m's gallery embeddings
#   nn      s(q, m) = max over g in G_m of e_q . e_g     G_m = member m's gallery embeddings
#
# proto stores one vector per member and averages out a bad photo; nn stores every gallery vector and
# tolerates a member with several different "looks" (early / late fall).

SCORINGS = ("proto", "nn")


def member_scores(q_embs, g_embs, g_labels, scoring="proto"):
    # -> (classes, S) where S[i, j] is the score of query i against member classes[j]
    q_embs, g_embs, g_labels = np.asarray(q_embs), np.asarray(g_embs), np.asarray(g_labels)
    if scoring == "proto":
        classes, protos = prototypes(g_embs, g_labels)
        return classes, q_embs @ protos.T
    if scoring == "nn":
        classes = sorted(set(g_labels))
        sims = q_embs @ g_embs.T                                    # (queries, gallery images)
        return classes, np.stack([sims[:, g_labels == c].max(axis=1) for c in classes], axis=1)
    raise ValueError(f"scoring must be one of {SCORINGS}, got {scoring!r}")


# ----- Metrics -----

def average_precision(sims, relevant):
    # One query against every gallery image. Sort by similarity; AP = mean of precision@k over the
    # positions k that hold a relevant image:  AP = (1 / R) * sum_k P@k * rel_k
    rel = np.asarray(relevant)[np.argsort(-np.asarray(sims))]
    if not rel.any():
        return float("nan")
    return float((np.cumsum(rel)[rel] / (np.flatnonzero(rel) + 1)).mean())


def rank_metrics(scores, q_labels, classes, top_k=5, sim_thresh=0.5, img_sims=None, g_labels=None):
    # scores: (queries, members) from member_scores. One true member per query image, so:
    #   rank      1 + number of members scoring strictly higher than the true one (ties count in our favour)
    #   rank1 / rank{k}   share of queries with rank == 1 / rank <= k
    #   mrr       mean of 1 / rank, over the full ranking (not cut at k)
    #   mAP       mean average_precision over gallery IMAGES (needs img_sims, g_labels); the same for
    #             both scorings, because it never looks at the member scores
    # Recall@k equals rank{k} and Precision@k equals rank{k} / k while every image has one label.
    # Queries whose class is not enrolled only feed the open-set rejection rate.
    scores, q_labels = np.asarray(scores), np.asarray(q_labels)
    column = {member: j for j, member in enumerate(classes)}        # member -> its column in scores
    enrolled = np.array([label in column for label in q_labels], dtype=bool)
    known = scores.max(axis=1) >= sim_thresh if len(scores) else np.zeros(0, dtype=bool)

    ranks, average_precisions = [], []
    for i in np.flatnonzero(enrolled):
        true_score = scores[i, column[q_labels[i]]]
        ranks.append(1 + int((scores[i] > true_score).sum()))
        if img_sims is not None:
            average_precisions.append(average_precision(img_sims[i], np.asarray(g_labels) == q_labels[i]))
    ranks = np.array(ranks)

    mean = lambda v: float(np.mean(v)) if len(v) else float("nan")
    return {
        "n_enrolled": len(ranks), "rank1": mean(ranks == 1), f"rank{top_k}": mean(ranks <= top_k),
        "mrr": mean(1 / ranks), "mAP": mean(average_precisions),
        "enrolled_wrongly_rejected": 1 - mean(known[enrolled]),
        "n_unknown": int((~enrolled).sum()), "unknown_correctly_rejected": 1 - mean(known[~enrolled]),
    }


def _scored(cat, embs, transform=None, scoring="proto"):
    # Shared by evaluate and threshold_sweep: gallery rows enrol, query + unknown rows are scored
    embs = np.asarray(embs) if transform is None else np.asarray(transform(np.asarray(embs)))
    split, cls = cat.split.to_numpy(), cat.cls.to_numpy()
    is_gallery = split == "gallery"
    is_query = np.isin(split, ["query", "unknown"])
    if not is_gallery.any():
        raise ValueError("no gallery rows in the catalogue: nothing is enrolled")
    classes, scores = member_scores(embs[is_query], embs[is_gallery], cls[is_gallery], scoring)
    image_sims = embs[is_query] @ embs[is_gallery].T                # every query against every gallery image
    return scores, cls[is_query], classes, image_sims, cls[is_gallery]


def evaluate(cat, embs, top_k=5, sim_thresh=0.5, transform=None, scoring="proto"):
    # cat rows and embs are aligned. Gallery rows enrol the classes; query + unknown rows are scored.
    # transform (optional) maps embeddings before scoring, e.g. a trained head.
    scores, q_labels, classes, img_sims, g_labels = _scored(cat, embs, transform, scoring)
    return rank_metrics(scores, q_labels, classes, top_k, sim_thresh, img_sims, g_labels)


def query_ranks(cat, embs, scoring="proto", transform=None):
    # One row per query image, indexed like cat: its member, that member's rank, the top pick and its score.
    # rank is NaN when the member is not enrolled.
    scores, q_labels, classes, _, _ = _scored(cat, embs, transform, scoring)
    column = {member: j for j, member in enumerate(classes)}
    ranks = [1 + int((row > row[column[label]]).sum()) if label in column else np.nan
             for row, label in zip(scores, q_labels)]
    is_query = cat.split.isin(["query", "unknown"]).to_numpy()
    return pd.DataFrame({"cls": q_labels, "rank": ranks, "predicted": np.asarray(classes)[scores.argmax(axis=1)],
                         "score": scores.max(axis=1)}, index=cat.index[is_query])


def kfold_query_ranks(cat, embs, k=5, seed=66, by="day", scoring="proto", in_gallery=None, in_query=None):
    # query_ranks over the k folds of ld.kfold_splits, stacked: an image is a query in at most one fold.
    # in_gallery / in_query (one bool per row) limit who may enrol and who may ask; the folds stay the same,
    # so two calls with different masks score the same images against different galleries.
    embs = np.asarray(embs)
    everyone = np.ones(len(cat), dtype=bool)
    in_gallery = everyone if in_gallery is None else np.asarray(in_gallery, dtype=bool)
    in_query = everyone if in_query is None else np.asarray(in_query, dtype=bool)
    parts = []
    for fold_number, fold_split in enumerate(ld.kfold_splits(cat, k, seed, by)):
        split = fold_split.to_numpy()
        keep = ((split == "gallery") & in_gallery) | ((split == "query") & in_query)
        parts.append(query_ranks(cat[keep].assign(split=split[keep]), embs[keep], scoring).assign(fold=fold_number))
    return pd.concat(parts)


def kfold_scored_ranks(cat, score_fold, k=5, seed=66, by="day"):
    # kfold_query_ranks for any way of scoring. score_fold(is_gallery, is_query) -> (classes, scores) with one
    # scores row per query, in catalogue order. -> one row per query: cls, rank (NaN if not enrolled), fold.
    cls = cat.cls.to_numpy()
    parts = []
    for fold_number, fold_split in enumerate(ld.kfold_splits(cat, k, seed, by)):
        is_gallery, is_query = (fold_split == "gallery").to_numpy(), (fold_split == "query").to_numpy()
        if not is_query.any():
            continue
        classes, scores = score_fold(is_gallery, is_query)
        column = {member: j for j, member in enumerate(classes)}
        ranks = [1 + int((row > row[column[label]]).sum()) if label in column else np.nan
                 for row, label in zip(scores, cls[is_query])]
        parts.append(pd.DataFrame({"cls": cls[is_query], "rank": ranks, "fold": fold_number},
                                  index=cat.index[is_query]))
    return pd.concat(parts)


# ----- Score variations: each takes (queries, members) score matrices and returns one -----

def standardize(scores):
    # Per query: z = (s - mean over members) / std over members. Puts two kinds of score on one scale
    # before they are added (nn scores run higher than proto scores; two models differ too).
    scores = np.asarray(scores, dtype=float)
    return (scores - scores.mean(axis=1, keepdims=True)) / (scores.std(axis=1, keepdims=True) + 1e-9)


def align_scores(classes, scores, all_classes, fill=-np.inf):
    # Spread the columns of scores (one per member in classes) over all_classes; members without a column get fill
    out = np.full((len(scores), len(all_classes)), fill, dtype=float)
    column = {member: j for j, member in enumerate(all_classes)}
    out[:, [column[member] for member in classes]] = scores
    return out


def rerank_top(first, second, k=5):
    # Order members by `first`, then re-order only its top k by `second`.
    # The same k members stay on top, so rank-k does not move; the order inside the top k can.
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    out = first.copy()
    rows = np.arange(len(first))[:, None]
    top = np.argsort(-first, axis=1)[:, :k]
    lift = first.max() - second.min() + 1.0             # puts every re-scored member above all the others
    out[rows, top] = second[rows, top] + lift
    return out


def pool_shots(scores, groups, shots, rng):
    # Several photos per identification: each query's scores are averaged with (shots - 1) other queries of
    # its group, drawn at random. A group with fewer queries uses what it has.
    scores, groups = np.asarray(scores, dtype=float), np.asarray(groups)
    rows_of = {}
    for row, group in enumerate(groups):
        rows_of.setdefault(group, []).append(row)
    out = scores.copy()
    for row, group in enumerate(groups):
        others = [other for other in rows_of[group] if other != row]
        if shots > 1 and others:
            extra = rng.choice(others, size=min(shots - 1, len(others)), replace=False)
            out[row] = scores[[row, *extra]].mean(axis=0)
    return out


def open_set_trials(cat, embs, repeats=20, hide_frac=0.2, k=5, seed=66, scoring="proto", kin=None):
    # Repeated random hold-out. Each repeat hides a random hide_frac of the members: they are not enrolled and
    # all their images become "unknown" queries. Everyone else is scored on one cross-day fold, as usual.
    # -> one row per (repeat, query): enrolled?, best member score, rank of the true member (NaN if hidden).
    # kin(member) -> group name (e.g. species) adds kin_enrolled: does a hidden member have a relative enrolled?
    rng = np.random.default_rng(seed)
    folds = ld.kfold_splits(cat, k, seed, by="day")
    cls = cat.cls.to_numpy()
    members = np.array(sorted(set(cls)))
    parts = []
    for repeat in range(repeats):
        hidden = set(rng.choice(members, max(1, round(len(members) * hide_frac)), replace=False).tolist())
        is_hidden = np.array([member in hidden for member in cls])
        split = folds[repeat % k].to_numpy().copy()
        split[is_hidden] = "unknown"
        trial = query_ranks(cat.assign(split=split), embs, scoring).assign(repeat=repeat)
        trial["enrolled"] = ~trial.cls.isin(hidden)
        if kin is not None:
            enrolled_kin = {kin(member) for member in members if member not in hidden}
            trial["kin_enrolled"] = trial.cls.map(kin).isin(enrolled_kin)
        parts.append(trial)
    return pd.concat(parts)


# ----- Open set: how well does a score separate enrolled queries from strangers? -----

def auroc(known, unknown):
    # P(a random enrolled query scores higher than a random stranger), ties counted half. 0.5 = no better than chance.
    # Mann-Whitney: with every score ranked together, AUROC = (sum of the known ranks - n(n+1)/2) / (n m).
    known, unknown = np.asarray(known, dtype=float), np.asarray(unknown, dtype=float)
    ranks = pd.Series(np.concatenate([known, unknown])).rank().to_numpy()
    n, m = len(known), len(unknown)
    return float((ranks[:n].sum() - n * (n + 1) / 2) / (n * m))


def rejected_at(known, unknown, wrongly_rejected=0.1):
    # Set the threshold so that this share of enrolled queries falls below it; -> share of strangers below it
    threshold = np.quantile(np.asarray(known, dtype=float), wrongly_rejected)
    return float((np.asarray(unknown, dtype=float) < threshold).mean())


def half_by_group(groups, seed=66):
    # A random half of the groups (e.g. photo observers) -> one bool per row. A group is never split,
    # so one person's photos all land on the same side.
    groups = np.asarray(groups)
    unique = pd.unique(groups)
    chosen = np.random.default_rng(seed).choice(unique, len(unique) // 2, replace=False)
    return np.isin(groups, chosen)


def compare_scoring(cat, embs, **kwargs):
    # One row per scoring method, same gallery and queries
    return pd.DataFrame({s: evaluate(cat, embs, scoring=s, **kwargs) for s in SCORINGS}).T


def evaluate_by_group(cat, embs, groups=ld.ALL_GROUPS, **kwargs):
    # Same scoring, with the queries restricted to one group at a time (the gallery stays complete)
    rows = {"all": evaluate(cat, embs, **kwargs)}
    is_query = cat.split.isin(["query", "unknown"])
    for group in groups:
        if group not in cat:
            continue                        # catalogue cached before this group existed: rebuild in 01
        keep = ((~is_query) | cat[group].astype(bool)).to_numpy()
        rows[group] = evaluate(cat[keep], np.asarray(embs)[keep], **kwargs)
    return pd.DataFrame(rows).T


def evaluate_kfold(cat, embs, k=5, seed=66, by="day", **kwargs):
    # Model selection: the metrics on each of ld.kfold_splits' folds, as mean and std over the folds.
    # by="day" keeps capture days together (cross-day), by="image" mixes them (see ld.kfold_splits).
    # Not for a head trained on the fixed split (pass no transform): its training days become queries.
    folds = pd.DataFrame([evaluate(cat.assign(split=s.to_numpy()), embs, **kwargs)
                          for s in ld.kfold_splits(cat, k, seed, by)])
    return pd.DataFrame({"mean": folds.mean(), "std": folds.std()})


def compare_protocols(cat, embs, k=5, seed=66, scorings=SCORINGS, **kwargs):
    # Both k-fold protocols x both member scores, side by side: columns (by, scoring, mean / std).
    # n_enrolled differs between them on purpose: by="image" can query members seen on only one day.
    return pd.concat({(by, s): evaluate_kfold(cat, embs, k, seed, by=by, scoring=s, **kwargs)
                      for by in ld.FOLD_UNITS for s in scorings}, axis=1)


def threshold_sweep(cat, embs, thresholds=None, transform=None, scoring="proto"):
    # How SIM_THRESH trades the two open-set errors. A query is "unknown" when its best member score
    # is below the threshold, so each row is just two shares of the best scores.
    scores, q_labels, classes, _, _ = _scored(cat, embs, transform, scoring)
    best = scores.max(axis=1)
    enrolled = np.isin(q_labels, classes)
    share = lambda v: float(np.mean(v)) if len(v) else float("nan")
    thresholds = np.linspace(0, 1, 21) if thresholds is None else thresholds
    rows = {round(float(t), 3): {"enrolled_wrongly_rejected": share(best[enrolled] < t),
                                 "unknown_correctly_rejected": share(best[~enrolled] < t)}
            for t in thresholds}
    return pd.DataFrame(rows).T.rename_axis("sim_thresh")


def evaluate_added_members(cat, embs, **kwargs):
    # Open-set enrolment: add the held-out classes to the gallery (ld.enrol_held_out), with no
    # retraining, and score only their queries against the enlarged gallery.
    added = ld.enrol_held_out(cat)
    changed = (added.split != cat.split).to_numpy()                 # the newly enrolled classes' rows
    keep = changed | (added.split == "gallery").to_numpy()
    return evaluate(added[keep], np.asarray(embs)[keep], **kwargs)
