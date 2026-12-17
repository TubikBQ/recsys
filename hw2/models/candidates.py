"""LightGCN, retrieval по содержанию и признаки i2i-пар."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def lightgcn(matrix, seed, dim=48, layers=2, steps=100, batch_size=4096, lr=0.025, reg=1e-4):
    """LightGCN с BPR-loss и Adam; вычисления только на графе лайков из history."""
    rng = np.random.default_rng(seed)
    n_users, n_items = matrix.shape
    adjacency = sparse.bmat([[None, matrix], [matrix.T, None]], format="csr")
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    inverse = np.zeros_like(degree)
    np.power(degree, -0.5, where=degree > 0, out=inverse)
    scaled = sparse.diags(inverse, format="csr")
    adjacency = (scaled @ adjacency @ scaled).tocsr()
    transpose = adjacency.T.tocsr()
    edge_users, edge_items = matrix.nonzero()
    counts = np.asarray(matrix.getnnz(axis=1))
    available_edges = counts[edge_users] < n_items
    edge_users, edge_items = edge_users[available_edges], edge_items[available_edges]
    if len(edge_users) == 0:
        raise ValueError("Для BPR нужны лайки и объекты без лайка для хотя бы одного пользователя.")

    embeddings = rng.normal(0, 0.1, size=(n_users + n_items, dim)).astype(np.float32)
    first, second = np.zeros_like(embeddings), np.zeros_like(embeddings)
    losses = []
    for step in range(1, steps + 1):
        ids = rng.integers(len(edge_users), size=batch_size)
        users, pos_ids = edge_users[ids], edge_items[ids]
        neg_ids = rng.integers(n_items, size=batch_size)
        reused = np.flatnonzero(np.asarray(matrix[users, neg_ids]).ravel())
        while reused.size:
            neg_ids[reused] = rng.integers(n_items, size=len(reused))
            reused = reused[np.asarray(matrix[users[reused], neg_ids[reused]]).ravel() > 0]

        final = embeddings.copy()
        layer = embeddings
        for _ in range(layers):
            layer = adjacency @ layer
            final += layer
        final /= layers + 1
        positives, negatives = pos_ids + n_users, neg_ids + n_users
        user_vectors = final[users]
        item_difference = final[positives] - final[negatives]
        margins = np.einsum("ij,ij->i", user_vectors, item_difference)
        slope = (-expit(-margins) / batch_size).astype(np.float32)
        losses.append(float(np.logaddexp(0, -margins).mean()))

        final_grad = np.zeros_like(embeddings)
        np.add.at(final_grad, users, slope[:, None] * item_difference)
        item_grad = slope[:, None] * user_vectors
        np.add.at(final_grad, positives, item_grad)
        np.add.at(final_grad, negatives, -item_grad)
        grad = final_grad.copy()
        layer_grad = final_grad
        for _ in range(layers):
            layer_grad = transpose @ layer_grad
            grad += layer_grad
        grad /= layers + 1
        np.add.at(grad, users, reg / batch_size * embeddings[users])
        np.add.at(grad, positives, reg / batch_size * embeddings[positives])
        np.add.at(grad, negatives, reg / batch_size * embeddings[negatives])
        first *= 0.9
        first += 0.1 * grad
        second *= 0.999
        second += 0.001 * np.square(grad)
        embeddings -= lr * (first / (1 - 0.9**step)) / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)

    final = embeddings.copy()
    layer = embeddings
    for _ in range(layers):
        layer = adjacency @ layer
        final += layer
    return normalize(final[n_users:]), losses


def encode_metadata(meta, seed):
    titles = (meta.title + " " + meta.description.str.slice(0, 500)).str.strip()
    lexical = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=80_000,
        dtype=np.float32,
    ).fit_transform(titles)
    character = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True,
        max_features=45_000, dtype=np.float32,
    ).fit_transform(titles)
    encoder = TruncatedSVD(n_components=min(96, lexical.shape[0] - 1, lexical.shape[1] - 1), random_state=seed)
    semantic = normalize(encoder.fit_transform(lexical)).astype(np.float32)
    return lexical.tocsr(), character.tocsr(), semantic, titles.ne("").to_numpy()


def top_neighbors(vectors, count, block_size=96):
    size = len(vectors)
    count = min(count, size - 1)
    result = np.empty((size, count), dtype=np.int32)
    indices = np.arange(size)
    for start in range(0, size, block_size):
        scores = vectors[start:start + block_size] @ vectors.T
        rows = np.arange(len(scores))
        scores[rows, start + rows] = -np.inf
        # Разрешаем граничные совпадения стабильно по порядку каталога.
        shortlisted = np.argpartition(-scores, count - 1, axis=1)[:, :count]
        for local, subset in enumerate(shortlisted):
            boundary = scores[local, subset].min()
            preceding = subset[scores[local, subset] > boundary]
            tied = indices[scores[local] == boundary][:count - len(preceding)]
            selected = np.concatenate((preceding, tied))
            result[start + local] = selected[np.lexsort((selected, -scores[local, selected]))]
    return result


FEATURES = (
    "graph_cos", "char_cos", "common_likes", "co_like_cos", "candidate_likes",
    "anchor_likes", "candidate_impressions", "candidate_rate", "graph_rank", "text_rank",
)


@dataclass
class Pairs:
    anchor: np.ndarray
    candidate: np.ndarray
    features: np.ndarray
    labels: np.ndarray
    slices: np.ndarray


def generate_pairs(matrix, impressions, graph, meta, seed, graph_k=65, text_k=35):
    lexical, character, semantic, has_text = encode_metadata(meta, seed)
    graph_top = top_neighbors(graph, graph_k)
    text_top = top_neighbors(semantic, text_k)
    text_valid = has_text & (np.linalg.norm(semantic, axis=1) > 0)
    anchors, candidates, graph_ranks, text_ranks = [], [], [], []
    slices = [0]
    for anchor, (near_graph, near_text) in enumerate(zip(graph_top, text_top)):
        ranks_graph = {item: rank for rank, item in enumerate(near_graph, 1)}
        ranks_text = {
            item: rank for rank, item in enumerate(near_text, 1)
            if text_valid[anchor] and text_valid[item]
        }
        merged = ranks_graph.keys() | ranks_text.keys()
        candidate_ids = sorted(merged)
        anchors.extend([anchor] * len(candidate_ids))
        candidates.extend(candidate_ids)
        graph_ranks.extend(1 / ranks_graph.get(item, np.inf) for item in candidate_ids)
        text_ranks.extend(1 / ranks_text.get(item, np.inf) for item in candidate_ids)
        slices.append(len(anchors))

    anchors = np.asarray(anchors, dtype=np.int32)
    candidates = np.asarray(candidates, dtype=np.int32)
    features = np.empty((len(anchors), len(FEATURES)), dtype=np.float32)
    labels = np.empty(len(anchors), dtype=np.int8)
    co_likes = (matrix.T @ matrix).tocsr()
    likes = np.asarray(matrix.sum(axis=0)).ravel()
    prior = float(likes.sum() / impressions.sum())

    for start in range(0, len(anchors), 10_000):
        batch = slice(start, start + 10_000)
        a, c = anchors[batch], candidates[batch]
        graph_cos = np.einsum("ij,ij->i", graph[a], graph[c])
        char_cos = np.asarray(character[a].multiply(character[c]).sum(axis=1)).ravel()
        common = np.asarray(co_likes[a, c]).ravel()
        features[batch] = np.column_stack((
            graph_cos, char_cos, np.log1p(common), common / np.sqrt(likes[a] * likes[c]),
            np.log1p(likes[c]), np.log1p(likes[a]), np.log1p(impressions[c]),
            (likes[c] + 10 * prior) / (impressions[c] + 10),
            graph_ranks[batch], text_ranks[batch],
        ))
        word_cos = np.asarray(lexical[a].multiply(lexical[c]).sum(axis=1)).ravel()
        semantic_cos = np.einsum("ij,ij->i", semantic[a], semantic[c])
        linked = (word_cos >= 0.18) | ((word_cos >= 0.04) & (semantic_cos >= 0.63))
        labels[batch] = np.where(text_valid[a] & text_valid[c], linked, -1)

    return Pairs(anchors, candidates, features, labels, np.asarray(slices))
