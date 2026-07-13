import hashlib
import json
import os
import random
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Iterable, Optional

import dgl
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


THRESHOLDS = np.linspace(0.05, 0.95, 19)


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    dgl.seed(seed)
    dgl.random.seed(seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {requested}")
    if device.type == "cuda" and device.index is not None:
        if device.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"Requested {requested}, but only {torch.cuda.device_count()} CUDA device(s) exist"
            )
    return device


def build_cosine_knn(
    features: torch.Tensor,
    k: int,
    block_size: int = 1024,
    memory_limit_gib: float = 3.5,
) -> torch.Tensor:
    """Exact cosine KNN without materializing the full N x N matrix."""
    if k < 1 or k >= features.shape[0]:
        raise ValueError("k must be between 1 and num_nodes - 1")
    normalized = F.normalize(features, p=2, dim=1, eps=1e-12)
    node_count = normalized.shape[0]
    blocks = []
    start = 0
    current_block = block_size
    while start < node_count:
        if normalized.is_cuda:
            allocated_gib = torch.cuda.memory_allocated(normalized.device) / (1024**3)
            if allocated_gib > memory_limit_gib and current_block > 512:
                current_block = 512
        stop = min(start + current_block, node_count)
        try:
            similarities = normalized[start:stop] @ normalized.T
        except torch.cuda.OutOfMemoryError:
            if current_block <= 512:
                raise
            torch.cuda.empty_cache()
            current_block = 512
            continue
        local_rows = torch.arange(stop - start, device=features.device)
        global_rows = torch.arange(start, stop, device=features.device)
        similarities[local_rows, global_rows] = -torch.inf
        # torch.topk is repeatable for fixed inputs/device.  Do not perturb the
        # cosine values to break ties: even an epsilon multiplied by a large
        # node id can become large enough to change genuine nearest neighbors.
        blocks.append(torch.topk(similarities, k=k, dim=1).indices)
        start = stop
    return torch.cat(blocks, dim=0)


def environmental_constraint_loss(
    neighborhood: torch.Tensor,
    knn_environment: torch.Tensor,
    labels: torch.Tensor,
    train_indices: torch.Tensor,
) -> torch.Tensor:
    similarities = F.cosine_similarity(neighborhood, knn_environment, dim=1)
    train_labels = labels[train_indices]
    normal_ids = train_indices[train_labels == 0]
    anomaly_ids = train_indices[train_labels == 1]
    if normal_ids.numel() == 0 or anomaly_ids.numel() == 0:
        raise ValueError("environmental loss requires both classes in the train split")

    normal_log_mean_exp = torch.logsumexp(similarities[normal_ids], dim=0) - torch.log(
        similarities.new_tensor(float(normal_ids.numel()))
    )
    anomaly_log_mean_exp = torch.logsumexp(
        similarities[anomaly_ids], dim=0
    ) - torch.log(similarities.new_tensor(float(anomaly_ids.numel())))
    return -(normal_log_mean_exp - anomaly_log_mean_exp)


def legacy_environment_loss(
    embedding: torch.Tensor,
    features: torch.Tensor,
    labels: torch.Tensor,
    train_indices: torch.Tensor,
) -> torch.Tensor:
    """The released indexing/math, retained only for baseline reproduction."""
    local_normal = torch.where(labels[train_indices] == 0)[0]
    local_anomaly = torch.where(labels[train_indices] == 1)[0]
    similarities = F.cosine_similarity(features, embedding)
    normal = torch.mean(similarities[local_normal])
    anomaly = torch.mean(similarities[local_anomaly])
    return -torch.log(normal / anomaly)


def best_f1_threshold(labels: np.ndarray, positive_probabilities: np.ndarray):
    best_f1 = -1.0
    best_threshold = float(THRESHOLDS[0])
    for threshold in THRESHOLDS:
        predictions = (positive_probabilities > threshold).astype(np.int64)
        score = f1_score(labels, predictions, average="macro", zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_threshold = float(threshold)
    return best_f1, best_threshold


def binary_metrics(
    labels: np.ndarray,
    positive_probabilities: np.ndarray,
    threshold: Optional[float] = None,
):
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(positive_probabilities, dtype=np.float64)
    if threshold is None:
        macro_f1, threshold = best_f1_threshold(labels, probabilities)
    else:
        predictions = (probabilities > threshold).astype(np.int64)
        macro_f1 = float(
            f1_score(labels, predictions, average="macro", zero_division=0)
        )
    predictions = (probabilities > threshold).astype(np.int64)
    return {
        "f1_macro": macro_f1,
        "auc": float(roc_auc_score(labels, probabilities)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "threshold": float(threshold),
    }


def indices_sha256(index_groups: Iterable[np.ndarray]) -> str:
    digest = hashlib.sha256()
    for indices in index_groups:
        values = np.asarray(indices, dtype=np.int64)
        digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


def _json_default(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=_json_default)
    os.replace(temporary, path)
