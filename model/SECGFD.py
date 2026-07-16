from dataclasses import dataclass
from typing import Optional

import dgl
import dgl.function as fn
import scipy.special
import sympy
import torch
import torch.nn as nn
import torch.nn.functional as F


def calculate_beta_coefficients(order: int, scale: str = "paper"):
    """Return ascending polynomial coefficients for the C+1 beta filters.

    The paper includes a 1/2 normalization in the beta kernel.  The released
    repository omits that common factor, so both variants are retained for the
    controlled reproduction sweep.
    """
    if order < 1:
        raise ValueError("order must be >= 1")
    if scale not in {"paper", "legacy"}:
        raise ValueError("beta scale must be 'paper' or 'legacy'")

    x = sympy.symbols("x")
    common_scale = 0.5 if scale == "paper" else 1.0
    coefficients = []
    for p in range(order + 1):
        q = order - p
        polynomial = sympy.poly(
            common_scale
            * (x / 2) ** p
            * (1 - x / 2) ** q
            / scipy.special.beta(p + 1, q + 1)
        )
        descending = polynomial.all_coeffs()
        coefficients.append(
            [float(descending[order - degree]) for degree in range(order + 1)]
        )
    return coefficients


def _edge_weight(graph: dgl.DGLGraph) -> torch.Tensor:
    if "weight" in graph.edata:
        return graph.edata["weight"].float().reshape(-1)
    return torch.ones(graph.num_edges(), device=graph.device)


def normalized_edge_weight(graph: dgl.DGLGraph) -> torch.Tensor:
    """Symmetric normalized edge weights preserving parallel-edge counts."""
    src, dst = graph.edges()
    weight = _edge_weight(graph)
    degree = torch.zeros(graph.num_nodes(), device=graph.device, dtype=weight.dtype)
    degree.scatter_add_(0, dst, weight)
    inv_sqrt = degree.clamp_min(1.0).pow(-0.5)
    return weight * inv_sqrt[src] * inv_sqrt[dst]


class NormalizedAdjacency(nn.Module):
    """Sparse multiplication by D^-1/2 A D^-1/2."""

    def __init__(self, graph: dgl.DGLGraph):
        super().__init__()
        self.graph = graph
        self.register_buffer("norm_weight", normalized_edge_weight(graph))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        with self.graph.local_scope():
            self.graph.ndata["h"] = features
            self.graph.edata["norm_weight"] = self.norm_weight.unsqueeze(-1)
            self.graph.update_all(
                fn.u_mul_e("h", "norm_weight", "m"), fn.sum("m", "out")
            )
            return self.graph.ndata["out"]


class BandConv(nn.Module):
    def __init__(
        self,
        theta,
        hidden_dim: Optional[int] = None,
        retain_legacy_unused_linear: bool = False,
    ):
        super().__init__()
        self.theta = tuple(float(value) for value in theta)
        # The released BandConv allocates a Linear layer even with lin=False.
        # It is mathematically unused, but retaining it in legacy mode is
        # necessary to reproduce the RNG stream and classifier initialization.
        self.legacy_unused_linear = (
            nn.Linear(hidden_dim, hidden_dim, bias=False)
            if retain_legacy_unused_linear
            else None
        )

    def forward(
        self, operator: NormalizedAdjacency, features: torch.Tensor
    ) -> torch.Tensor:
        current = features
        output = self.theta[0] * current
        for coefficient in self.theta[1:]:
            current = current - operator(current)
            output = output + coefficient * current
        return output


class HighPassConv(nn.Module):
    def __init__(self, order: int, epsilon: float):
        super().__init__()
        if order < 1:
            raise ValueError("high-pass order must be >= 1")
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        self.order = order
        self.epsilon = float(epsilon)

    def forward(
        self, operator: NormalizedAdjacency, features: torch.Tensor
    ) -> torch.Tensor:
        output = features
        for _ in range(self.order):
            output = self.epsilon * output - operator(output)
        return output


class LinearGraphConv(nn.Module):
    """GraphConv-equivalent linear layer without a zero-degree safety error."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(
        self, operator: NormalizedAdjacency, features: torch.Tensor
    ) -> torch.Tensor:
        return self.linear(operator(features))


class LegacyEnvironment(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, graph: dgl.DGLGraph):
        super().__init__()
        self.operator = NormalizedAdjacency(graph)
        self.conv1 = LinearGraphConv(in_dim, hidden_dim)
        self.conv2 = LinearGraphConv(hidden_dim, in_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = F.relu(self.conv1(self.operator, features))
        return self.conv2(self.operator, hidden)


@dataclass
class SECGFDOutput:
    logits: torch.Tensor
    shared: torch.Tensor
    environment_neighborhood: Optional[torch.Tensor] = None
    environment_knn: Optional[torch.Tensor] = None
    legacy_environment: Optional[torch.Tensor] = None


class SECGFD(nn.Module):
    """SEC-GFD with independently switchable paper-aligned components."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        spectral_graph: dgl.DGLGraph,
        environment_graph: dgl.DGLGraph,
        order: int = 2,
        epsilon: float = 1.0,
        beta_scale: str = "paper",
        correct_hybrid: bool = True,
        correct_environment: bool = True,
        use_band_pass: bool = True,
        use_high_pass: bool = True,
        use_environment: bool = True,
        knn_indices: Optional[torch.Tensor] = None,
        environment_hops: int = 2,
    ):
        super().__init__()
        if not use_band_pass and not use_high_pass:
            raise ValueError("at least one of band-pass or high-pass must be enabled")
        if environment_hops != 2:
            raise ValueError(
                "This reproduction implements exact scalable target masking for env_hops=2"
            )
        if use_environment and correct_environment and knn_indices is None:
            raise ValueError("paper environmental mode requires KNN indices")

        self.correct_hybrid = correct_hybrid
        self.correct_environment = correct_environment
        self.use_band_pass = use_band_pass
        self.use_high_pass = use_high_pass
        self.use_environment = use_environment
        self.order = order
        self.spectral_operator = NormalizedAdjacency(spectral_graph)
        self.environment_operator = (
            NormalizedAdjacency(environment_graph)
            if use_environment and correct_environment
            else None
        )

        coefficients = calculate_beta_coefficients(order, beta_scale)
        self.band_filters = nn.ModuleList(
            BandConv(
                theta,
                hidden_dim=hidden_dim,
                retain_legacy_unused_linear=not correct_hybrid,
            )
            for theta in (coefficients if use_band_pass else [])
        )
        if use_high_pass:
            high_orders = range(1, order) if correct_hybrid else range(1, 3)
        else:
            high_orders = []
        high_epsilon = epsilon if correct_hybrid else 1.0
        self.high_filters = nn.ModuleList(
            HighPassConv(filter_order, high_epsilon) for filter_order in high_orders
        )

        self.encoder1 = nn.Linear(in_dim, hidden_dim)
        self.encoder2 = nn.Linear(hidden_dim, hidden_dim)
        band_count = len(self.band_filters) + len(self.high_filters)
        self.aggregate = nn.Linear(hidden_dim * band_count, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, out_dim)

        if not use_environment:
            self.register_buffer("knn_indices", torch.empty(0, dtype=torch.long))
            self.register_buffer("two_hop_diagonal", torch.empty(0))
            self.legacy_environment = None
        elif correct_environment:
            self.register_buffer("knn_indices", knn_indices.long())
            diagonal = self._two_hop_diagonal(environment_graph)
            self.register_buffer("two_hop_diagonal", diagonal)
            self.legacy_environment = None
        else:
            self.register_buffer("knn_indices", torch.empty(0, dtype=torch.long))
            self.register_buffer("two_hop_diagonal", torch.empty(0))
            self.legacy_environment = LegacyEnvironment(
                in_dim, hidden_dim, environment_graph
            )

    @property
    def band_count(self) -> int:
        return len(self.band_filters) + len(self.high_filters)

    @property
    def band_pass_count(self) -> int:
        return len(self.band_filters)

    @property
    def high_pass_count(self) -> int:
        return len(self.high_filters)

    def _two_hop_diagonal(self, graph: dgl.DGLGraph) -> torch.Tensor:
        # FraudYelp/FraudAmazon homogeneous graphs are symmetric.  For a
        # symmetric normalized adjacency, diag(S^2)_v = sum_u S_vu^2.
        _, dst = graph.edges()
        norm = self.environment_operator.norm_weight
        diagonal = torch.zeros(graph.num_nodes(), device=graph.device)
        diagonal.scatter_add_(0, dst, norm.square())
        return diagonal

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        hidden = F.relu(self.encoder1(features))
        return F.relu(self.encoder2(hidden))

    def _paper_environment(self, shared: torch.Tensor):
        hop1 = self.environment_operator(shared)
        hop2 = self.environment_operator(hop1)
        hop2 = hop2 - self.two_hop_diagonal.unsqueeze(-1) * shared
        neighborhood = 0.5 * (hop1 + hop2)
        knn = shared[self.knn_indices].mean(dim=1)
        return neighborhood, knn

    def forward(
        self, features: torch.Tensor, compute_environment: bool = True
    ) -> SECGFDOutput:
        shared = self.encode(features)
        bands = [
            layer(self.spectral_operator, shared) for layer in self.band_filters
        ]
        bands.extend(
            layer(self.spectral_operator, shared) for layer in self.high_filters
        )
        hybrid = F.relu(self.aggregate(torch.cat(bands, dim=-1)))
        logits = self.classifier(hybrid)

        if not compute_environment or not self.use_environment:
            return SECGFDOutput(logits, shared, None, None, None)

        if self.correct_environment:
            neighborhood, knn = self._paper_environment(shared)
            return SECGFDOutput(logits, shared, neighborhood, knn, None)

        legacy = self.legacy_environment(features)
        return SECGFDOutput(logits, shared, None, None, legacy)
