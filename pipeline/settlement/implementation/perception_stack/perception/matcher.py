"""Gallery-fitted SKU matching with a shared within-class Mahalanobis metric."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular


DEFAULT_SHRINKAGE = .90
ARTIFACT_VERSION = 1


def unit_rows(features):
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2 or not np.isfinite(features).all():
        raise ValueError("Expected a finite image-by-feature matrix")
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if (norms <= 1e-12).any():
        raise ValueError("Cannot normalize a zero feature vector")
    return features / norms


class SKUMatcher:
    """Fit on 05 only; score independent AOIs with a frozen shared metric."""

    @classmethod
    def fit(cls, gallery_features, gallery_labels, *, shrinkage=DEFAULT_SHRINKAGE, metadata=None):
        if not 0 < shrinkage <= 1:
            raise ValueError("shrinkage must be in (0, 1]")
        original = np.asarray(gallery_features, dtype=np.float32)
        gallery = unit_rows(original)
        labels = np.asarray(gallery_labels, dtype=str)
        if labels.shape != (len(gallery),) or not len(gallery) or (labels == "").any():
            raise ValueError("One nonempty SKU label is required per reference image")
        codes = np.array(sorted(set(labels)))
        degrees = len(gallery)-len(codes)
        if degrees <= 0:
            raise ValueError("At least one SKU needs multiple images to estimate within-class scatter")
        means, residuals = [], np.empty_like(gallery)
        for code in codes:
            mask = labels == code
            mean = gallery[mask].mean(axis=0)
            means.append(mean)
            residuals[mask] = gallery[mask]-mean
        means = np.stack(means)
        within = residuals.T @ residuals / degrees
        tau = float(np.trace(within)/within.shape[0])
        if tau <= 0:
            raise ValueError("Gallery has no within-SKU variation to estimate the shared metric")
        covariance = (1-shrinkage)*within + shrinkage*tau*np.eye(within.shape[0])
        digest = hashlib.sha256(original.tobytes())
        digest.update(json.dumps(labels.tolist(), ensure_ascii=True).encode("ascii"))
        info = dict(metadata or {})
        info.update(artifact_version=ARTIFACT_VERSION, metric="shared_within_mahalanobis",
                    shrinkage=float(shrinkage), tau=tau, feature_dim=within.shape[0],
                    gallery_images=len(gallery), sku_count=len(codes), degrees_of_freedom=degrees,
                    fit_inputs_sha256=digest.hexdigest(), fit_uses_query=False,
                    post_metric_l2_normalization=False,
                    score="negative squared Mahalanobis distance")
        return cls(original, labels, codes, means, unit_rows(means), within, covariance, info)

    def __init__(self, gallery, labels, codes, means, centers, within, covariance, metadata):
        self.gallery = gallery
        self.labels = labels
        self.codes = codes
        self.means = means
        self.centers = centers
        self.within = within
        self.covariance = covariance
        self.metadata = metadata
        self.cholesky = np.linalg.cholesky(covariance)
        self.transformed_centers = self.transform(centers)

    def transform(self, features):
        features = np.asarray(features, dtype=np.float64)
        if features.ndim != 2 or features.shape[1] != self.covariance.shape[0]:
            raise ValueError("Feature dimensions do not match the fitted SKU library")
        if not np.isfinite(features).all():
            raise ValueError("Features must be finite")
        # Row-vector equivalent of L^-1 x; do not normalize after this step.
        return solve_triangular(self.cholesky, features.T, lower=True, check_finite=False).T

    def score(self, features, *, metric="mahalanobis"):
        query = unit_rows(features)
        if metric == "cosine":
            return query @ self.centers.T
        if metric != "mahalanobis":
            raise ValueError("metric must be mahalanobis or cosine")
        query = self.transform(query)
        distances = (np.sum(query*query, axis=1)[:, None] +
                     np.sum(self.transformed_centers**2, axis=1)[None, :] -
                     2*query @ self.transformed_centers.T)
        if distances.min(initial=0) < -1e-8:
            raise ArithmeticError("Unexpected negative squared distance")
        return -np.maximum(distances, 0)

    def predict(self, features, *, top_k=10, metric="mahalanobis"):
        if not 1 <= top_k <= len(self.codes):
            raise ValueError("top_k must be between 1 and the SKU count")
        scores = self.score(features, metric=metric)
        order = np.argsort(-scores, axis=1, kind="stable")
        sorted_scores = np.take_along_axis(scores, order, axis=1)
        tied = np.any(sorted_scores[:, 1:] == sorted_scores[:, :-1], axis=1)
        if tied.any():
            # Match the historical experiment without scoring all references on every query.
            sims = np.asarray(features, dtype=np.float32)[tied] @ self.gallery.T
            maximum = np.stack([sims[:, self.labels == code].max(axis=1)
                                for code in self.codes], axis=1)
            order[tied] = np.lexsort((-maximum, -scores[tied]), axis=1)
        ranked_scores = np.take_along_axis(scores, order, axis=1)
        return {"skus": self.codes[order[:, :top_k]],
                "scores": ranked_scores[:, :top_k], "all_scores": scores,
                "margin": ranked_scores[:, 0]-ranked_scores[:, 1] if len(self.codes) > 1 else
                          np.full(len(scores), np.nan)}

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            np.savez_compressed(stream, gallery=self.gallery, labels=self.labels, codes=self.codes,
                                means=self.means, centers=self.centers, within=self.within,
                                covariance=self.covariance,
                                metadata=np.array(json.dumps(self.metadata, ensure_ascii=True)))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"]))
            if metadata["artifact_version"] != ARTIFACT_VERSION:
                raise ValueError("Unsupported SKU library artifact version")
            arrays = [data[key] for key in ("gallery", "labels", "codes", "means", "centers", "within", "covariance")]
        gallery, labels, codes, means, centers, within, covariance = arrays
        dimension = metadata["feature_dim"]
        if (gallery.shape != (metadata["gallery_images"], dimension) or
                labels.shape != (len(gallery),) or centers.shape != (len(codes), dimension) or
                means.shape != centers.shape or within.shape != (dimension, dimension) or
                covariance.shape != within.shape or len(codes) != metadata["sku_count"]):
            raise ValueError("SKU library shapes do not match its metadata")
        if not np.array_equal(codes, np.array(sorted(set(labels)))):
            raise ValueError("SKU library labels and candidate ordering disagree")
        for array in (gallery, means, centers, within, covariance):
            if not np.isfinite(array).all():
                raise ValueError("SKU library contains nonfinite numbers")
        if not np.allclose(centers, unit_rows(means), rtol=1e-12, atol=1e-12):
            raise ValueError("SKU center normalization is inconsistent")
        alpha, tau = metadata["shrinkage"], metadata["tau"]
        expected = (1-alpha)*within+alpha*tau*np.eye(dimension)
        if not np.allclose(covariance, expected, rtol=1e-12, atol=1e-12):
            raise ValueError("SKU covariance does not match its shrinkage configuration")
        return cls(*arrays, metadata)
