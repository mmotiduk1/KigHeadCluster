from dataclasses import dataclass
import numpy as np

from .store import get_meta, group


@dataclass(frozen=True)
class Parameters:
    algorithm: str = "HDBSCAN"
    minimum: int = 5
    strictness: float = .55
    pca: int = 0

    def validate(self):
        if self.minimum < 2 or not 0 < self.strictness < 1 or self.pca < 0:
            raise ValueError("聚类参数超出范围")


def normalize(matrix):
    lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(lengths, 1e-12)


def vectors(rows):
    return normalize(np.stack([np.frombuffer(row["vector"], dtype="<f4") for row in rows]))


def labels_for(matrix, options):
    options.validate()
    n, dimensions = matrix.shape
    if n < options.minimum:
        return np.full(n, -1, dtype=int)
    from sklearn.cluster import AgglomerativeClustering, DBSCAN, HDBSCAN
    from sklearn.decomposition import PCA

    x = normalize(matrix)
    if 0 < options.pca < min(n, dimensions):
        x = normalize(PCA(options.pca, random_state=0).fit_transform(x))
    epsilon = .04 + .50 * (1 - options.strictness)
    if options.algorithm == "HDBSCAN":
        neighbors = min(n, max(2, round(2 + (options.minimum - 2) * options.strictness)))
        model = HDBSCAN(min_cluster_size=options.minimum, min_samples=neighbors,
                        metric="euclidean", n_jobs=2, cluster_selection_method="eom")
    elif options.algorithm == "DBSCAN":
        model = DBSCAN(eps=epsilon, min_samples=options.minimum, metric="cosine", n_jobs=2)
    elif options.algorithm == "层次聚类":
        model = AgglomerativeClustering(n_clusters=None, distance_threshold=epsilon,
                                         linkage="average", metric="cosine")
    else:
        raise ValueError("未知聚类算法")
    labels = model.fit_predict(x)
    for label in set(labels) - {-1}:
        subset = labels == label
        if subset.sum() < options.minimum:
            labels[subset] = -1
        elif options.algorithm == "HDBSCAN":
            labels[subset & (model.probabilities_ < .15 + .60 * options.strictness)] = -1
            if (labels == label).sum() < options.minimum:
                labels[labels == label] = -1
    return labels


def feature_rows(db, unlocked=False):
    signature = get_meta(db, "signature")[0]
    condition = " AND COALESCE(g.locked,0)=0" if unlocked else ""
    return db.execute("""
        SELECT h.id,h.gid,f.vector,p.path FROM heads h JOIN photos p ON p.id=h.photo
        JOIN features f ON f.head=h.id LEFT JOIN groups g ON g.id=h.gid
        WHERE p.active=1 AND f.signature=?""" + condition + " ORDER BY h.id", (signature,)).fetchall()


def recluster(db, options, checkpoint=lambda: None):
    rows = feature_rows(db, unlocked=True)
    labels = labels_for(vectors(rows), options) if rows else []
    checkpoint()
    db.execute("UPDATE heads SET gid=NULL WHERE gid IN (SELECT id FROM groups WHERE locked=0)")
    db.execute("DELETE FROM groups WHERE locked=0 AND manual=0")
    mapping = {label: group(db) for label in sorted(set(labels) - {-1})}
    db.executemany("UPDATE heads SET gid=? WHERE id=?",
                   ((mapping.get(label), row["id"]) for row, label in zip(rows, labels)))


def search(rows, query, limit=100):
    if not rows:
        return []
    scores = vectors(rows) @ normalize(np.asarray(query).reshape(1, -1))[0]
    return [(rows[i]["id"], float(scores[i])) for i in np.argsort(-scores)[:limit]]


def summarize(matrix, labels):
    if len(labels) == 0:
        return "无可用特征"
    labels = np.asarray(labels)
    matrix = normalize(matrix)
    centroids, within = [], []
    for label in sorted(set(labels) - {-1}):
        members = matrix[labels == label]
        total = members.sum(axis=0)
        centroids.append(total)
        if len(members) > 1:
            within.append((total @ total - (members * members).sum()) /
                          (len(members) * (len(members) - 1)))
    between = []
    if len(centroids) > 1:
        centers = normalize(np.stack(centroids))
        count = len(centers)
        # Mean off-diagonal similarity without a quadratic temporary matrix.
        total = centers.sum(axis=0)
        between.append((total @ total - (centers * centers).sum()) / (count * (count - 1)))
    fmt = lambda values: f"{np.mean(values):.3f}" if values else "—"
    return (f"{len(centroids)} 组，离群 {(labels == -1).mean():.1%}，"
            f"平均组内余弦 {fmt(within)}，平均组间中心余弦 {fmt(between)}")

