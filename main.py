import argparse
import hashlib
import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import dgl
import numpy as np
import sklearn
import torch
import torch.nn.functional as F

from dataset import (
    DataSplit,
    PreparedGraphs,
    make_legacy_split,
    make_paper_split,
    prepare_fraud_graphs,
    save_split,
)
from model.SECGFD import SECGFD
from utils import (
    binary_metrics,
    build_cosine_knn,
    environmental_constraint_loss,
    legacy_environment_loss,
    resolve_device,
    setup_seed,
    write_json,
)


@dataclass(frozen=True)
class RunConfig:
    dataset: str = "yelp"
    implementation: str = "paper"
    hidden_dim: int = 64
    order: int = 2
    epochs: int = 100
    learning_rate: float = 0.01
    weight_decay: float = 0.0
    epsilon: float = 1.0
    knn_k: int = 10
    environment_hops: int = 2
    alpha: float = 5.0 / 6.0
    legacy_lambda: float = 0.2
    beta_scale: str = "paper"
    correct_hybrid: Optional[bool] = None
    correct_environment: Optional[bool] = None
    use_band_pass: bool = True
    use_high_pass: bool = True
    use_environment: bool = True
    knn_algorithm_version: int = 2

    def __post_init__(self):
        if not self.use_band_pass and not self.use_high_pass:
            raise ValueError("at least one of band-pass or high-pass must be enabled")

    def component_flags(self):
        if self.implementation not in {"legacy", "paper"}:
            raise ValueError("implementation must be legacy or paper")
        default = self.implementation == "paper"
        hybrid = default if self.correct_hybrid is None else self.correct_hybrid
        environment = (
            default if self.correct_environment is None else self.correct_environment
        )
        return hybrid, environment

    @property
    def identifier(self):
        serialized = json.dumps(asdict(self), sort_keys=True).encode("utf-8")
        return hashlib.sha256(serialized).hexdigest()[:12]


def environment_manifest(device: torch.device):
    manifest = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "dgl": dgl.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "device": str(device),
    }
    if device.type == "cuda":
        manifest["gpu"] = torch.cuda.get_device_name(device)
        manifest["cuda"] = torch.version.cuda
    return manifest


def _tensor_indices(values: np.ndarray, device: torch.device):
    return torch.as_tensor(values, dtype=torch.long, device=device)


def build_model(
    data: PreparedGraphs,
    config: RunConfig,
    knn_indices: Optional[torch.Tensor],
):
    correct_hybrid, correct_environment = config.component_flags()
    beta_scale = config.beta_scale
    if not correct_hybrid and config.implementation == "legacy":
        beta_scale = "legacy"
    return SECGFD(
        in_dim=data.features.shape[1],
        hidden_dim=config.hidden_dim,
        out_dim=2,
        spectral_graph=data.spectral,
        environment_graph=data.environment,
        order=config.order,
        epsilon=config.epsilon,
        beta_scale=beta_scale,
        correct_hybrid=correct_hybrid,
        correct_environment=correct_environment,
        use_band_pass=config.use_band_pass,
        use_high_pass=config.use_high_pass,
        use_environment=config.use_environment,
        knn_indices=knn_indices,
        environment_hops=config.environment_hops,
    )


def combine_training_losses(
    config: RunConfig,
    classification_loss: torch.Tensor,
    environment_loss: Optional[torch.Tensor],
) -> torch.Tensor:
    """Apply the objective associated with a full or ablated SEC-GFD model."""
    if not config.use_environment:
        if environment_loss is not None:
            raise ValueError("environment loss must be absent when environment is disabled")
        return classification_loss
    if environment_loss is None:
        raise ValueError("environment loss is required when environment is enabled")
    _, correct_environment = config.component_flags()
    if correct_environment:
        return (
            config.alpha * classification_loss
            + (1.0 - config.alpha) * environment_loss
        )
    return classification_loss + config.legacy_lambda * environment_loss


def train_trial(
    data: PreparedGraphs,
    split: DataSplit,
    config: RunConfig,
    seed: int,
    device: torch.device,
    knn_indices: Optional[torch.Tensor] = None,
    output_dir: Optional[Path] = None,
    capture_test_history: bool = True,
    verbose: bool = True,
):
    setup_seed(seed)
    correct_hybrid, correct_environment = config.component_flags()
    model = build_model(data, config, knn_indices).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    train_indices = _tensor_indices(split.train, device)
    validation_indices = _tensor_indices(split.validation, device)
    test_indices = _tensor_indices(split.test, device)
    train_labels = data.labels[train_indices]
    normal_count = int((train_labels == 0).sum().item())
    anomaly_count = int((train_labels == 1).sum().item())
    positive_weight = normal_count / anomaly_count
    class_weight = torch.tensor([1.0, positive_weight], device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_validation_score = -np.inf
    best_validation = None
    best_test_probabilities = None
    validation_history = []
    test_history = []
    nan_epochs = []
    inf_epochs = []
    started = time.perf_counter()

    for epoch in range(config.epochs):
        model.train()
        output = model(data.features)
        classification_loss = F.cross_entropy(
            output.logits[train_indices], train_labels, weight=class_weight
        )
        if config.use_environment and correct_environment:
            environment_loss = environmental_constraint_loss(
                output.environment_neighborhood,
                output.environment_knn,
                data.labels,
                train_indices,
            )
        elif config.use_environment:
            environment_loss = legacy_environment_loss(
                output.legacy_environment,
                data.features,
                data.labels,
                train_indices,
            )
        else:
            environment_loss = None
        loss = combine_training_losses(
            config, classification_loss, environment_loss
        )

        scalar_loss = float(loss.detach().cpu())
        if np.isnan(scalar_loss):
            nan_epochs.append(epoch)
        if np.isinf(scalar_loss):
            inf_epochs.append(epoch)
        if config.implementation == "paper" and not np.isfinite(scalar_loss):
            raise RuntimeError(f"Non-finite paper loss at epoch {epoch}: {scalar_loss}")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            evaluation_output = model(data.features, compute_environment=False)
            probabilities = evaluation_output.logits.softmax(dim=1)[:, 1]
        validation_probabilities = (
            probabilities[validation_indices].detach().cpu().numpy()
        )
        validation_labels = data.labels[validation_indices].detach().cpu().numpy()
        validation_metrics = binary_metrics(
            validation_labels, validation_probabilities
        )
        validation_score = (
            validation_metrics["f1_macro"] + validation_metrics["auc"]
        )
        validation_record = {
            "epoch": epoch,
            "loss": scalar_loss,
            "classification_loss": float(classification_loss.detach().cpu()),
            "environment_loss": (
                None
                if environment_loss is None
                else float(environment_loss.detach().cpu())
            ),
            **validation_metrics,
            "selection_score": validation_score,
        }
        validation_history.append(validation_record)

        current_test_probabilities = (
            probabilities[test_indices].detach().cpu().numpy().astype(np.float32)
        )
        if capture_test_history:
            test_history.append(current_test_probabilities)
        if validation_score > best_validation_score:
            best_validation_score = validation_score
            best_validation = validation_record
            best_test_probabilities = current_test_probabilities.copy()

        if verbose and (epoch == 0 or (epoch + 1) % 10 == 0):
            print(
                f"seed={seed} epoch={epoch:03d} loss={scalar_loss:.6f} "
                f"val_f1={validation_metrics['f1_macro']:.6f} "
                f"val_auc={validation_metrics['auc']:.6f}"
            )

    elapsed = time.perf_counter() - started
    peak_memory_mib = None
    if device.type == "cuda":
        peak_memory_mib = torch.cuda.max_memory_allocated(device) / (1024**2)

    summary = {
        "config": asdict(config),
        "config_id": config.identifier,
        "seed": seed,
        "environment": environment_manifest(device),
        "dataset_statistics": asdict(data.statistics),
        "split": split.manifest(),
        "class_weight_positive": positive_weight,
        "band_count": model.band_count,
        "band_pass_count": model.band_pass_count,
        "high_pass_count": model.high_pass_count,
        "best_validation": best_validation,
        "nan_epochs": nan_epochs,
        "inf_epochs": inf_epochs,
        "runtime_seconds": elapsed,
        "peak_gpu_memory_mib": peak_memory_mib,
        "validation_history": validation_history,
    }

    prediction_payload = {
        "best_clean_test_probabilities": best_test_probabilities,
        "test_probabilities_by_epoch": (
            np.stack(test_history) if capture_test_history else np.empty((0, 0))
        ),
    }
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        prediction_path = output_dir / "predictions.npz"
        np.savez_compressed(prediction_path, **prediction_payload)
        summary["prediction_file"] = str(prediction_path.resolve())
        write_json(output_dir / "training_result.json", summary)

    return summary, prediction_payload


def evaluate_unblinded(
    training_summary,
    prediction_payload,
    labels: torch.Tensor,
    split: DataSplit,
):
    test_labels = labels.detach().cpu().numpy()[split.test]
    clean = binary_metrics(
        test_labels,
        prediction_payload["best_clean_test_probabilities"],
        threshold=training_summary["best_validation"]["threshold"],
    )
    clean["selected_epoch"] = training_summary["best_validation"]["epoch"]

    repo_best = None
    for epoch, probabilities in enumerate(
        prediction_payload["test_probabilities_by_epoch"]
    ):
        metrics = binary_metrics(test_labels, probabilities)
        metrics["selected_epoch"] = epoch
        metrics["selection_score"] = metrics["f1_macro"] + metrics["auc"]
        if repo_best is None or metrics["selection_score"] > repo_best["selection_score"]:
            repo_best = metrics
    if repo_best is None:
        raise ValueError("repo_compat evaluation requires per-epoch test predictions")
    return {"clean": clean, "repo_compat": repo_best}


def load_prediction_payload(training_summary):
    with np.load(training_summary["prediction_file"]) as archive:
        return {key: archive[key] for key in archive.files}


def parse_args():
    parser = argparse.ArgumentParser(description="SEC-GFD paper reproduction")
    parser.add_argument("--dataset", choices=["yelp", "amazon"], default="yelp")
    parser.add_argument(
        "--implementation", choices=["legacy", "paper"], default="paper"
    )
    parser.add_argument(
        "--eval-protocol", choices=["clean", "repo_compat"], default="clean"
    )
    parser.add_argument(
        "--split-protocol", choices=["paper", "legacy"], default="paper"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-seed", type=int, default=2)
    parser.add_argument("--eligible-start", type=int, default=None)
    parser.add_argument("--hid-dim", type=int, default=64)
    parser.add_argument("--epoch", type=int, default=100)
    parser.add_argument("--order", type=int, default=2)
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--knn-k", type=int, default=10)
    parser.add_argument("--env-hops", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=5.0 / 6.0)
    parser.add_argument("--lemda", type=float, default=None)
    parser.add_argument("--beta-scale", choices=["paper", "legacy"], default="paper")
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--without-band-pass", action="store_true")
    parser.add_argument("--without-high-pass", action="store_true")
    parser.add_argument("--without-environment", action="store_true")
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--save-dir", default="repro_results/single")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.implementation == "paper" and args.lemda is not None:
        raise SystemExit("--lemda is legacy-only; paper mode uses --alpha")
    legacy_lambda = 0.2 if args.lemda is None else args.lemda
    config = RunConfig(
        dataset=args.dataset,
        implementation=args.implementation,
        hidden_dim=args.hid_dim,
        order=args.order,
        epochs=args.epoch,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        epsilon=args.epsilon,
        knn_k=args.knn_k,
        environment_hops=args.env_hops,
        alpha=args.alpha,
        legacy_lambda=legacy_lambda,
        beta_scale=args.beta_scale,
        use_band_pass=not args.without_band_pass,
        use_high_pass=not args.without_high_pass,
        use_environment=not args.without_environment,
    )
    device = resolve_device(args.device)
    data = prepare_fraud_graphs(
        args.dataset,
        args.data_path,
        simplify=args.implementation != "legacy",
    ).to(device)
    eligible_start = args.eligible_start
    if eligible_start is None:
        eligible_start = 3305 if args.dataset == "amazon" else 0
    split_builder = (
        make_paper_split if args.split_protocol == "paper" else make_legacy_split
    )
    split = split_builder(data.labels, args.split_seed, eligible_start)
    output_dir = Path(args.save_dir) / config.identifier / f"seed_{args.seed}"
    save_split(output_dir.parent / "split.npz", split)

    _, correct_environment = config.component_flags()
    knn_indices = None
    if config.use_environment and correct_environment:
        knn_indices = build_cosine_knn(data.features, config.knn_k)

    summary, predictions = train_trial(
        data=data,
        split=split,
        config=config,
        seed=args.seed,
        device=device,
        knn_indices=knn_indices,
        output_dir=output_dir,
        capture_test_history=True,
    )
    evaluations = evaluate_unblinded(summary, predictions, data.labels, split)
    summary["evaluation"] = evaluations
    write_json(output_dir / "result.json", summary)
    print(json.dumps(evaluations[args.eval_protocol], indent=2))


if __name__ == "__main__":
    main()
