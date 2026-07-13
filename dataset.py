from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import dgl
import numpy as np
import torch
from dgl.data import FraudAmazonDataset, FraudYelpDataset
from dgl.data.utils import load_graphs
from sklearn.model_selection import train_test_split

from utils import indices_sha256


@dataclass
class GraphStatistics:
    dataset: str
    nodes: int
    features: int
    anomalies: int
    anomaly_ratio: float
    directed_relation_edges: int
    directed_simple_edges_without_loops: int
    unique_unordered_pairs: int
    isolated_nodes_without_loops: int


@dataclass
class PreparedGraphs:
    spectral: dgl.DGLGraph
    environment: dgl.DGLGraph
    features: torch.Tensor
    labels: torch.Tensor
    statistics: GraphStatistics

    def to(self, device: torch.device):
        spectral = self.spectral.to(device)
        environment = self.environment.to(device)
        return PreparedGraphs(
            spectral=spectral,
            environment=environment,
            features=spectral.ndata["feature"],
            labels=spectral.ndata["label"],
            statistics=self.statistics,
        )


@dataclass
class DataSplit:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    split_seed: int
    eligible_start: int
    sha256: str

    def manifest(self):
        return {
            "split_seed": self.split_seed,
            "eligible_start": self.eligible_start,
            "sha256": self.sha256,
            "counts": {
                "train": int(len(self.train)),
                "validation": int(len(self.validation)),
                "test": int(len(self.test)),
            },
        }


def _fraud_dataset(name: str, data_path: Optional[str]):
    keyword = {} if data_path is None else {"raw_dir": str(data_path)}
    if name == "yelp":
        return FraudYelpDataset(**keyword)
    if name == "amazon":
        return FraudAmazonDataset(**keyword)
    raise ValueError(f"Paper reproduction supports yelp/amazon, got: {name}")


def _homogeneous_fraud_graph(name: str, data_path: Optional[str]):
    dataset = _fraud_dataset(name, data_path)
    heterogeneous = dataset[0]
    directed_relation_edges = sum(
        heterogeneous.num_edges(edge_type) for edge_type in heterogeneous.etypes
    )
    graph = dgl.to_homogeneous(
        heterogeneous,
        ndata=["feature", "label", "train_mask", "val_mask", "test_mask"],
    )
    graph.ndata["label"] = graph.ndata["label"].long().squeeze(-1)
    graph.ndata["feature"] = graph.ndata["feature"].float()
    return graph, int(directed_relation_edges)


def _weighted_simple(graph: dgl.DGLGraph) -> dgl.DGLGraph:
    simple = dgl.to_simple(
        graph,
        return_counts="weight",
        copy_ndata=True,
        copy_edata=False,
        aggregator="sum",
    )
    simple.edata["weight"] = simple.edata["weight"].float()
    return simple


def _remove_self_loops(graph: dgl.DGLGraph) -> dgl.DGLGraph:
    source, destination = graph.edges()
    keep = source != destination
    output = dgl.edge_subgraph(
        graph, keep, relabel_nodes=False, store_ids=False
    )
    output.edata["weight"] = graph.edata["weight"][keep]
    return output


def _add_single_self_loop(graph: dgl.DGLGraph) -> dgl.DGLGraph:
    graph = _remove_self_loops(graph)
    nodes = torch.arange(graph.num_nodes(), device=graph.device)
    loop_data = {
        "weight": torch.ones(graph.num_nodes(), device=graph.device)
    }
    return dgl.add_edges(graph, nodes, nodes, data=loop_data)


def prepare_fraud_graphs(
    name: str,
    data_path: Optional[str] = None,
    simplify: bool = True,
) -> PreparedGraphs:
    homogeneous, relation_edges = _homogeneous_fraud_graph(name, data_path)
    simple = _weighted_simple(homogeneous)
    if simplify:
        propagation_graph = simple
    else:
        propagation_graph = homogeneous
        propagation_graph.edata["weight"] = torch.ones(
            propagation_graph.num_edges(), device=propagation_graph.device
        )
    environment = _remove_self_loops(propagation_graph)
    spectral = _add_single_self_loop(propagation_graph)

    simple_without_loops = _remove_self_loops(simple)
    source, destination = simple_without_loops.edges()
    unique_pairs = int((source < destination).sum().item())
    if simple_without_loops.num_edges() != 2 * unique_pairs:
        raise ValueError(
            "Exact two-hop target masking requires a symmetric fraud graph"
        )
    isolated = int((environment.in_degrees() == 0).sum().item())
    labels = spectral.ndata["label"]
    features = spectral.ndata["feature"]
    statistics = GraphStatistics(
        dataset=name,
        nodes=spectral.num_nodes(),
        features=features.shape[1],
        anomalies=int(labels.sum().item()),
        anomaly_ratio=float(labels.float().mean().item()),
        directed_relation_edges=relation_edges,
        directed_simple_edges_without_loops=simple_without_loops.num_edges(),
        unique_unordered_pairs=unique_pairs,
        isolated_nodes_without_loops=isolated,
    )
    return PreparedGraphs(spectral, environment, features, labels, statistics)


def make_paper_split(
    labels: torch.Tensor,
    split_seed: int = 2,
    eligible_start: int = 0,
) -> DataSplit:
    labels_numpy = labels.detach().cpu().numpy()
    eligible = np.arange(eligible_start, len(labels_numpy), dtype=np.int64)
    train, remainder = train_test_split(
        eligible,
        train_size=0.4,
        stratify=labels_numpy[eligible],
        random_state=split_seed,
        shuffle=True,
    )
    validation, test = train_test_split(
        remainder,
        test_size=2.0 / 3.0,
        stratify=labels_numpy[remainder],
        random_state=split_seed,
        shuffle=True,
    )
    train = np.asarray(train, dtype=np.int64)
    validation = np.asarray(validation, dtype=np.int64)
    test = np.asarray(test, dtype=np.int64)
    return DataSplit(
        train=train,
        validation=validation,
        test=test,
        split_seed=split_seed,
        eligible_start=eligible_start,
        sha256=indices_sha256([train, validation, test]),
    )


def make_legacy_split(
    labels: torch.Tensor,
    split_seed: int = 2,
    eligible_start: int = 0,
) -> DataSplit:
    labels_numpy = labels.detach().cpu().numpy()
    eligible = np.arange(eligible_start, len(labels_numpy), dtype=np.int64)
    train, remainder = train_test_split(
        eligible,
        train_size=0.4,
        stratify=labels_numpy[eligible],
        random_state=split_seed,
        shuffle=True,
    )
    validation, test = train_test_split(
        remainder,
        test_size=0.67,
        stratify=labels_numpy[remainder],
        random_state=split_seed,
        shuffle=True,
    )
    train = np.asarray(train, dtype=np.int64)
    validation = np.asarray(validation, dtype=np.int64)
    test = np.asarray(test, dtype=np.int64)
    return DataSplit(
        train=train,
        validation=validation,
        test=test,
        split_seed=split_seed,
        eligible_start=eligible_start,
        sha256=indices_sha256([train, validation, test]),
    )


def save_split(path, split: DataSplit) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        train=split.train,
        validation=split.validation,
        test=split.test,
        split_seed=np.asarray(split.split_seed),
        eligible_start=np.asarray(split.eligible_start),
        sha256=np.asarray(split.sha256),
    )


class Dataset:
    """Backward-compatible loader retained for external users of the repo."""

    def __init__(
        self,
        name="yelp",
        homo=True,
        del_ratio=0.0,
        data_path: Optional[str] = None,
    ):
        if not homo:
            raise ValueError("SEC-GFD reproduction requires a homogeneous graph")
        if del_ratio != 0:
            raise ValueError(
                "Edge deletion is intentionally disabled for the Table 2 reproduction"
            )
        if name in {"yelp", "amazon"}:
            self.graph = prepare_fraud_graphs(name, data_path).spectral
            return
        if name in {"tfinance", "tsocial", "reddit"}:
            base = Path(data_path or "/data")
            graphs, _ = load_graphs(str(base / name))
            self.graph = graphs[0]
            return
        raise ValueError(f"Unknown dataset: {name}")
