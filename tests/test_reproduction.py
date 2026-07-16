import unittest

import dgl
import numpy as np
import torch

from dataset import make_paper_split
from main import RunConfig, combine_training_losses
from model.SECGFD import (
    HighPassConv,
    NormalizedAdjacency,
    SECGFD,
    calculate_beta_coefficients,
)
from utils import build_cosine_knn, environmental_constraint_loss


def weighted_graph(num_nodes, source, destination, self_loops=False):
    source = list(source)
    destination = list(destination)
    if self_loops:
        source.extend(range(num_nodes))
        destination.extend(range(num_nodes))
    graph = dgl.graph((source, destination), num_nodes=num_nodes)
    graph.edata["weight"] = torch.ones(graph.num_edges())
    return graph


class ReproductionTests(unittest.TestCase):
    def test_exact_yelp_split_counts_and_disjointness(self):
        labels = torch.zeros(45954, dtype=torch.long)
        labels[-6677:] = 1
        split = make_paper_split(labels, split_seed=2)
        self.assertEqual(
            (len(split.train), len(split.validation), len(split.test)),
            (18381, 9191, 18382),
        )
        train = set(split.train.tolist())
        validation = set(split.validation.tolist())
        test = set(split.test.tolist())
        self.assertFalse(train & validation)
        self.assertFalse(train & test)
        self.assertFalse(validation & test)
        self.assertEqual(len(train | validation | test), 45954)

    def test_paper_band_count(self):
        environment = weighted_graph(4, [0, 1, 2, 3], [1, 0, 3, 2])
        spectral = weighted_graph(
            4, [0, 1, 2, 3], [1, 0, 3, 2], self_loops=True
        )
        knn = torch.tensor([[1], [0], [3], [2]])
        model_c2 = SECGFD(
            3, 4, 2, spectral, environment, order=2, knn_indices=knn
        )
        model_c5 = SECGFD(
            3, 4, 2, spectral, environment, order=5, knn_indices=knn
        )
        self.assertEqual(model_c2.band_count, 4)
        self.assertEqual(model_c5.band_count, 10)

    def test_table3_ablation_band_counts(self):
        environment = weighted_graph(4, [0, 1, 2, 3], [1, 0, 3, 2])
        spectral = weighted_graph(
            4, [0, 1, 2, 3], [1, 0, 3, 2], self_loops=True
        )
        knn = torch.tensor([[1], [0], [3], [2]])
        full = SECGFD(3, 4, 2, spectral, environment, order=2, knn_indices=knn)
        without_high = SECGFD(
            3,
            4,
            2,
            spectral,
            environment,
            order=2,
            knn_indices=knn,
            use_high_pass=False,
        )
        without_band = SECGFD(
            3,
            4,
            2,
            spectral,
            environment,
            order=2,
            knn_indices=knn,
            use_band_pass=False,
        )
        self.assertEqual(
            (full.band_pass_count, full.high_pass_count, full.band_count),
            (3, 1, 4),
        )
        self.assertEqual(
            (
                without_high.band_pass_count,
                without_high.high_pass_count,
                without_high.band_count,
            ),
            (3, 0, 3),
        )
        self.assertEqual(
            (
                without_band.band_pass_count,
                without_band.high_pass_count,
                without_band.band_count,
            ),
            (0, 1, 1),
        )

    def test_without_environment_has_no_environment_branch_or_loss(self):
        environment = weighted_graph(2, [0, 1], [1, 0])
        spectral = weighted_graph(2, [0, 1], [1, 0], self_loops=True)
        model = SECGFD(
            2,
            4,
            2,
            spectral,
            environment,
            order=2,
            use_environment=False,
        )
        output = model(torch.randn(2, 2))
        self.assertIsNone(model.environment_operator)
        self.assertIsNone(model.legacy_environment)
        self.assertIsNone(output.environment_neighborhood)
        self.assertIsNone(output.environment_knn)
        classification_loss = torch.tensor(2.5, requires_grad=True)
        config = RunConfig(use_environment=False)
        combined = combine_training_losses(config, classification_loss, None)
        self.assertIs(combined, classification_loss)

    def test_disabling_all_spectral_filters_is_rejected(self):
        with self.assertRaises(ValueError):
            RunConfig(use_band_pass=False, use_high_pass=False)

    def test_beta_paper_scale_is_half_legacy(self):
        paper = calculate_beta_coefficients(2, "paper")
        legacy = calculate_beta_coefficients(2, "legacy")
        np.testing.assert_allclose(np.asarray(paper), 0.5 * np.asarray(legacy))

    def test_epsilon_one_is_normalized_laplacian(self):
        graph = weighted_graph(2, [0, 1], [1, 0])
        operator = NormalizedAdjacency(graph)
        features = torch.tensor([[1.0], [3.0]])
        high_pass = HighPassConv(order=1, epsilon=1.0)
        expected = features - operator(features)
        torch.testing.assert_close(high_pass(operator, features), expected)

    def test_target_feature_cannot_return_at_hop_two(self):
        environment = weighted_graph(2, [0, 1], [1, 0])
        spectral = weighted_graph(2, [0, 1], [1, 0], self_loops=True)
        knn = torch.tensor([[1], [0]])
        model = SECGFD(
            1, 1, 2, spectral, environment, order=2, knn_indices=knn
        )
        shared = torch.tensor([[2.0], [5.0]])
        neighborhood, _ = model._paper_environment(shared)
        hop1 = model.environment_operator(shared)
        corrected_hop2 = 2.0 * neighborhood - hop1
        torch.testing.assert_close(corrected_hop2, torch.zeros_like(corrected_hop2))

    def test_knn_excludes_self(self):
        features = torch.tensor(
            [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [-1.0, 0.0]]
        )
        indices = build_cosine_knn(features, k=2, block_size=2)
        rows = torch.arange(len(features)).unsqueeze(1)
        self.assertFalse(bool((indices == rows).any()))
        torch.testing.assert_close(indices, build_cosine_knn(features, 2, 3))

    def test_environment_loss_is_finite_and_reaches_shared_encoder(self):
        environment = weighted_graph(
            4,
            [0, 1, 1, 2, 2, 3, 3, 0],
            [1, 0, 2, 1, 3, 2, 0, 3],
        )
        spectral = weighted_graph(
            4,
            [0, 1, 1, 2, 2, 3, 3, 0],
            [1, 0, 2, 1, 3, 2, 0, 3],
            self_loops=True,
        )
        features = torch.tensor(
            [[1.0, 0.0], [0.7, 0.3], [0.0, 1.0], [-0.5, 0.5]]
        )
        labels = torch.tensor([0, 0, 1, 1])
        train = torch.tensor([1, 3])
        knn = build_cosine_knn(features, k=1, block_size=2)
        model = SECGFD(
            2, 4, 2, spectral, environment, order=2, knn_indices=knn
        )
        output = model(features)
        loss = environmental_constraint_loss(
            output.environment_neighborhood,
            output.environment_knn,
            labels,
            train,
        )
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        gradient = model.encoder1.weight.grad
        self.assertIsNotNone(gradient)
        self.assertGreater(float(gradient.abs().sum()), 0.0)

    def test_isolated_node_forward_is_finite(self):
        environment = weighted_graph(3, [0, 1], [1, 0])
        spectral = weighted_graph(3, [0, 1], [1, 0], self_loops=True)
        knn = torch.tensor([[1], [0], [0]])
        model = SECGFD(
            2, 4, 2, spectral, environment, order=2, knn_indices=knn
        )
        output = model(torch.randn(3, 2))
        self.assertTrue(bool(torch.isfinite(output.logits).all()))
        self.assertTrue(bool(torch.isfinite(output.environment_neighborhood).all()))


if __name__ == "__main__":
    unittest.main()

