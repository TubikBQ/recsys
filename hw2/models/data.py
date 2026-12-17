"""Детерминированная подвыборка и разбиение оценок Дзена."""
import ast
import csv
import gzip
import hashlib
import heapq
import json
from collections import Counter
from pathlib import Path


def stable_key(value, seed, purpose):
    content = f"{seed}:{purpose}:{value}".encode()
    return int.from_bytes(hashlib.blake2b(content, digest_size=8).digest(), "big")


def parse_ratings(value):
    # Файл хранит строковое представление Python dict с числовыми оценками.
    try:
        return json.loads(value.replace("'", '"'))
    except json.JSONDecodeError:
        return ast.literal_eval(value)


def sample_users(data_dir, max_users, seed):
    ratings = data_dir / "user_ratings.gz"
    stat = ratings.stat()
    cache = data_dir / f"sample-v1-{seed}-{max_users}-{stat.st_size}-{stat.st_mtime_ns}.json.gz"
    if cache.exists():
        with gzip.open(cache, "rt", encoding="utf-8") as source:
            return json.load(source)

    csv.field_size_limit(16 * 1024**2)
    selected = []
    raw_train_items, raw_test_items = set(), set()
    train_counts, test_counts = Counter(), Counter()
    users = eligible = 0

    with gzip.open(ratings, "rt", encoding="utf-8-sig", newline="") as source:
        for record in csv.DictReader(source):
            user = record["userId"]
            train = parse_ratings(record["trainRatings"])
            test = parse_ratings(record["testRatings"])
            users += 1
            counts = Counter(train.values())
            train_counts.update(counts)
            test_counts.update(test.values())
            raw_train_items.update(map(int, train))
            raw_test_items.update(map(int, test))
            if counts[1] < 8 or counts[0] < 8:
                continue
            eligible += 1
            entry = (-stable_key(user, seed, "sample"), user, train, test)
            if len(selected) < max_users:
                heapq.heappush(selected, entry)
            elif entry[:2] > selected[0][:2]:
                heapq.heapreplace(selected, entry)

    rows = [list(entry[1:]) for entry in sorted(selected, reverse=True)]
    raw = {
        "users": users,
        "eligible": eligible,
        "train_items": len(raw_train_items),
        "test_items": len(raw_test_items),
        "items": len(raw_train_items | raw_test_items),
        "train_counts": dict(train_counts),
        "test_counts": dict(test_counts),
    }
    record = (rows, raw)
    temporary = cache.with_suffix(".partial")
    with gzip.open(temporary, "wt", encoding="utf-8") as out:
        json.dump(record, out, ensure_ascii=False)
    temporary.replace(cache)
    return record


def split_train(rows, seed):
    import numpy as np

    result = []
    for user, train, _ in rows:
        rng = np.random.default_rng(stable_key(user, seed, "split"))
        history, fit, validation = {}, {}, {}
        # Стратификация сохраняет оба класса во всех трёх частях.
        item_groups = {}
        for item, rating in train.items():
            item_groups.setdefault(rating, []).append(item)
        for rating, items in sorted(item_groups.items()):
            # Небинарные оценки остаются известными показами, но не метками модели.
            if rating not in (0, 1):
                history.update(dict.fromkeys(items, rating))
                continue
            items.sort(key=int)
            rng.shuffle(items)
            n_fit = max(1, round(0.20 * len(items)))
            n_val = max(1, round(0.15 * len(items)))
            fit.update(dict.fromkeys(items[:n_fit], rating))
            validation.update(dict.fromkeys(items[n_fit:n_fit + n_val], rating))
            history.update(dict.fromkeys(items[n_fit + n_val:], rating))
        result.append((history, fit, validation))
    return result


def make_catalog(splits, max_items):
    likes = Counter(item for history, _, _ in splits for item, rating in history.items() if rating == 1)
    return sorted(likes, key=lambda item: (-likes[item], int(item)))[:max_items]


def history_matrix(splits, item_index):
    import numpy as np
    from scipy.sparse import csr_matrix

    user_indices, item_indices = [], []
    impressions = np.zeros(len(item_index), dtype=np.int64)
    for user, (history, _, _) in enumerate(splits):
        for item, rating in history.items():
            index = item_index.get(item)
            if index is None:
                continue
            impressions[index] += 1
            if rating == 1:
                user_indices.append(user)
                item_indices.append(index)
    matrix = csr_matrix(
        (np.ones(len(item_indices), dtype=np.float32), (user_indices, item_indices)),
        shape=(len(splits), len(item_index)),
    )
    return matrix, impressions


def load_metadata(data_dir, catalog):
    import pandas as pd

    csv.field_size_limit(16 * 1024**2)
    wanted = set(catalog)
    selected = {}
    with gzip.open(data_dir / "item_meta.gz", "rt", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        by_name = {col.lower(): col for col in reader.fieldnames}
        identifiers = ("itemid", "item_id", "docid", "documentid", "id")
        identifier = next((by_name[name] for name in identifiers if name in by_name), None)
        if identifier is None:
            raise ValueError(f"Столбец идентификатора не найден: {reader.fieldnames}")
        fields = {}
        for field, names in {
            "title": ("title", "name", "headline"),
            "description": ("description", "summary", "snippet", "text", "content"),
        }.items():
            fields[field] = next((by_name[name] for name in names if name in by_name), None)
        if fields["title"] is None and fields["description"] is None:
            raise ValueError(f"Текстовые столбцы не найдены: {reader.fieldnames}")
        for row in reader:
            item = row[identifier]
            if item in wanted:
                selected[item] = {field: (row.get(column) or "").strip() for field, column in fields.items()}
    return pd.DataFrame.from_dict(selected, orient="index", columns=list(fields)).reindex(catalog).fillna(""), fields


def data_counts(rows, raw, catalog):
    import pandas as pd

    train_items = {item for _, train, _ in rows for item in train}
    test_items = {item for _, _, test in rows for item in test}
    return pd.DataFrame(
        {
            "Архив": [raw["users"], raw["train_items"], raw["test_items"], raw["items"],
                      sum(raw["train_counts"].values()), sum(raw["test_counts"].values())],
            "Подвыборка": [len(rows), len(train_items), len(test_items), len(train_items | test_items),
                           sum(len(train) for _, train, _ in rows), sum(len(test) for _, _, test in rows)],
            "В каталоге": [len(rows), len(catalog), len(test_items.intersection(catalog)), len(catalog),
                           sum(sum(item in catalog for item in train) for _, train, _ in rows),
                           sum(sum(item in catalog for item in test) for _, _, test in rows)],
        },
        index=["Пользователи", "Объекты train", "Объекты test", "Объекты всего",
               "Взаимодействия train", "Взаимодействия test"],
    )
