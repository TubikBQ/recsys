"""Обучение двух бустингов и измерение качества списков."""
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .data import stable_key


def train_relevance(pairs, catalog, seed):
    fold = np.array([stable_key(item, seed, "relevance") % 10 for item in catalog])
    known = pairs.labels >= 0
    pair_fold = fold[pairs.anchor]
    candidate_fold = fold[pairs.candidate]
    training = known & (pair_fold < 7) & (candidate_fold < 7)
    development = known & (pair_fold == 7) & (candidate_fold <= 7)
    evaluation = known & (pair_fold >= 8)
    model = HistGradientBoostingClassifier(
        max_iter=110, learning_rate=0.1, max_leaf_nodes=23, min_samples_leaf=40,
        l2_regularization=1.0, early_stopping=False, random_state=seed,
    ).fit(pairs.features[training], pairs.labels[training])
    return model.predict_proba(pairs.features)[:, 1], training, development, evaluation


def pair_maps(pairs, keep):
    lookup = []
    for left, right in zip(pairs.slices[:-1], pairs.slices[1:]):
        lookup.append({int(pairs.candidate[i]): i for i in range(left, right) if keep[i]})
    return lookup


@dataclass
class UserCase:
    anchors: np.ndarray
    seen: np.ndarray
    targets: set


def prepare_cases(queries, holdouts, item_index):
    cases = []
    audit = Counter()
    for history, holdout in zip(queries, holdouts, strict=True):
        targets = {item for item, rating in holdout.items() if rating == 1}
        audit["Пользователи до фильтров"] += 1
        audit["Целевые оценки 1 до фильтров"] += len(targets)
        seen_targets = targets.intersection(history)
        targets -= seen_targets
        out_of_catalog = {item for item in targets if item not in item_index}
        targets -= out_of_catalog
        audit["Цели удалены как просмотренные"] += len(seen_targets)
        audit["Цели вне каталога"] += len(out_of_catalog)
        if not targets:
            audit["Пользователи без допустимых целей"] += 1
            continue
        anchors = np.array([item_index[item] for item, rating in history.items()
                            if rating == 1 and item in item_index], dtype=np.int32)
        if not anchors.size:
            audit["Пользователи без опорных лайков"] += 1
            audit["Цели пользователей без опорных лайков"] += len(targets)
            continue
        seen = np.array([item_index[item] for item in history if item in item_index], dtype=np.int32)
        cases.append(UserCase(anchors, seen, {item_index[item] for item in targets}))
        audit["Пользователи в оценке"] += 1
        audit["Допустимые цели в знаменателе"] += len(targets)
    return cases, audit


def pair_lists(pairs, scores, keep):
    lists = []
    for left, right in zip(pairs.slices[:-1], pairs.slices[1:]):
        selected = keep[left:right]
        lists.append((pairs.candidate[left:right][selected], scores[left:right][selected]))
    return lists


def _top_indices(scores, count):
    eligible = np.flatnonzero(np.isfinite(scores))
    count = min(count, len(eligible))
    if count == 0:
        return eligible
    values = scores[eligible]
    boundary = np.partition(values, len(values) - count)[-count]
    greater = eligible[values > boundary]
    tied = eligible[values == boundary][:count - len(greater)]
    chosen = np.concatenate((greater, tied))
    return chosen[np.lexsort((chosen, -scores[chosen]))]


def recommend(cases, lists, limit, popularity=None):
    n_items = len(lists)
    scored = []
    for case in cases:
        scores = np.full(n_items, -np.inf) if popularity is None else popularity.copy()
        if popularity is None:
            for anchor in case.anchors:
                indices, values = lists[anchor]
                np.maximum.at(scores, indices, values)
        scores[case.seen] = -np.inf
        order = _top_indices(scores, limit)
        scored.append((order, scores[order]))
    return scored


def recall(cases, ranked, threshold=-np.inf):
    recalls = [sum(int(item) in case.targets for item in items[scores >= threshold]) / len(case.targets)
               for case, (items, scores) in zip(cases, ranked, strict=True)]
    return float(np.mean(recalls))


def tune_threshold(cases, raw_ranks, relevance, labels, development, min_retained=0.90):
    reference = recall(cases, raw_ranks)
    thresholds = np.unique(np.r_[0.0, np.quantile(relevance[development], np.linspace(0.10, 0.90, 17))])
    records = []
    for cut in thresholds:
        chosen = development & (relevance >= cut)
        records.append((cut, float(labels[chosen].mean()), recall(cases, raw_ranks, cut)))
    table = pd.DataFrame(records, columns=["Порог", "Доля связанных", "Recall@M"])
    feasible = table[table["Recall@M"] >= min_retained * reference]
    best = feasible.sort_values(["Доля связанных", "Recall@M", "Порог"], ascending=[False, False, True]).iloc[0]
    return float(best["Порог"]), table


def attraction_examples(splits, item_index, lookup, stage):
    positions, labels, groups = [], [], []
    total_labeled = 0
    n_groups = 0
    for history, fit, validation in splits:
        holdout = fit if stage == "fit" else validation
        judged = {item_index[item]: rating for item, rating in holdout.items()
                  if rating in (0, 1) and item in item_index}
        total_labeled += len(judged)
        for anchor, rating in history.items():
            if rating != 1 or anchor not in item_index:
                continue
            candidates = lookup[item_index[anchor]]
            n_groups += 1
            start = len(positions)
            for item in candidates.keys() & judged.keys():
                positions.append(candidates[item])
                labels.append(judged[item])
            if len(positions) > start:
                groups.append(slice(start, len(positions)))
    audit = {"Группы с опорным лайком": n_groups, "Группы с оценками в списке": len(groups),
             "Оценки в каталоге (до сопоставления)": total_labeled,
             "Примеры пользователь–опора–кандидат": len(labels), "Положительные примеры": sum(labels)}
    return np.asarray(positions, dtype=np.int32), np.asarray(labels, dtype=np.int8), groups, audit


def train_attraction(pairs, relevance, keep, item_index, splits, seed):
    features = np.column_stack((pairs.features, relevance.astype(np.float32)))
    lookup = pair_maps(pairs, keep)
    positions, labels, _, fit_audit = attraction_examples(splits, item_index, lookup, "fit")
    model = HistGradientBoostingClassifier(
        learning_rate=0.08, max_iter=130, max_leaf_nodes=19, min_samples_leaf=25,
        l2_regularization=2.0, early_stopping=False, random_state=seed,
    ).fit(features[positions], labels)
    scores = np.full(len(relevance), np.nan)
    scores[keep] = model.predict_proba(features[keep])[:, 1]
    return scores, lookup, fit_audit


DISCOUNTS = 1 / np.log2(np.arange(2, 12))


def group_ndcg(positions, labels, groups, relevance, attraction, candidates):
    values = {"Релевантность": [], "Аттрактивность": []}
    mixed = no_positive = 0
    for group in groups:
        ys, ids = labels[group], positions[group]
        positives = int(ys.sum())
        if not positives:
            no_positive += 1
            continue
        if positives == len(ids):
            continue
        mixed += 1
        ideal = DISCOUNTS[:positives].sum()
        for name, scores in (("Релевантность", relevance), ("Аттрактивность", attraction)):
            order = np.lexsort((candidates[ids], -scores[ids]))[:10]
            values[name].append(float(ys[order] @ DISCOUNTS[:len(order)] / ideal))
    counts = {"Группы без положительных оценок": no_positive, "Группы только с положительными": len(groups) - mixed - no_positive,
              "Группы с 0 и 1 в оценке": mixed}
    return pd.DataFrame({name: [np.mean(results) if results else np.nan] for name, results in values.items()},
                        index=["NDCG@10"]).T, counts


def top10_metrics(cases, ranked):
    recalls, ndcgs = [], []
    for case, (items, _) in zip(cases, ranked, strict=True):
        hits = np.asarray([int(item) in case.targets for item in items[:10]])
        recalls.append(hits.sum() / len(case.targets))
        ndcgs.append((hits @ DISCOUNTS[:len(hits)]) / DISCOUNTS[:len(case.targets)].sum())
    return {"NDCG@10": np.mean(ndcgs), "Recall@10": np.mean(recalls),
            "Средняя длина выдачи": float(np.mean([min(len(items), 10) for items, _ in ranked]))}
