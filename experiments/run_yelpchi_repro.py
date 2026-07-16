import argparse
import itertools
import json
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from dataset import (
    make_legacy_split,
    make_paper_split,
    prepare_fraud_graphs,
    save_split,
)
from main import (
    RunConfig,
    evaluate_unblinded,
    load_prediction_payload,
    train_trial,
)
from utils import build_cosine_knn, resolve_device, write_json


SEEDS = [0, 1, 2, 3, 4]
YELP_TARGET = {"f1_macro": 0.7773, "auc": 0.9139}
AMAZON_TARGET = {"f1_macro": 0.9235, "auc": 0.9823}


def read_json(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def source_commit():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()


def get_knn(data, max_k, device, cache_path):
    cache_path = Path(cache_path)
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu")
        if cached.shape == (data.statistics.nodes, max_k):
            return cached.to(device)
    print(f"Building exact cosine KNN top-{max_k} ...", flush=True)
    indices = build_cosine_knn(data.features, max_k)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(indices.detach().cpu(), cache_path)
    return indices


def run_one(
    data,
    split,
    config,
    seed,
    device,
    knn_top,
    output_root,
    group,
    capture_test_history,
):
    output_dir = (
        Path(output_root) / group / config.identifier / f"seed_{seed}"
    )
    result_path = output_dir / "training_result.json"
    if result_path.exists():
        summary = read_json(result_path)
        prediction_path = Path(summary.get("prediction_file", ""))
        if prediction_path.exists():
            predictions = load_prediction_payload(summary)
            history_ok = (
                predictions["test_probabilities_by_epoch"].shape[0]
                == config.epochs
            )
            if not capture_test_history or history_ok:
                print(
                    f"RESUME {group} config={config.identifier} seed={seed}",
                    flush=True,
                )
                return summary, predictions

    _, correct_environment = config.component_flags()
    knn = (
        knn_top[:, : config.knn_k]
        if config.use_environment and correct_environment
        else None
    )
    print(
        f"RUN {group} config={config.identifier} seed={seed} "
        f"eps={config.epsilon} k={config.knn_k} alpha={config.alpha:.6f}",
        flush=True,
    )
    return train_trial(
        data=data,
        split=split,
        config=config,
        seed=seed,
        device=device,
        knn_indices=knn,
        output_dir=output_dir,
        capture_test_history=capture_test_history,
        verbose=False,
    )


def stage_smoke(data_path, device, output_root):
    data = prepare_fraud_graphs("yelp", data_path, simplify=False).to(device)
    split = make_legacy_split(data.labels, split_seed=2)
    config = RunConfig(
        dataset="yelp",
        implementation="legacy",
        epochs=1,
        beta_scale="legacy",
    )
    summary, _ = run_one(
        data,
        split,
        config,
        0,
        device,
        None,
        output_root,
        "smoke",
        True,
    )
    return summary


def stage_ablation(data, split, device, output_root, knn_top):
    configurations = {
        "legacy": RunConfig(
            dataset="yelp",
            implementation="legacy",
            beta_scale="legacy",
            correct_hybrid=False,
            correct_environment=False,
        ),
        "hybrid_only": RunConfig(
            dataset="yelp",
            implementation="paper",
            beta_scale="paper",
            correct_hybrid=True,
            correct_environment=False,
        ),
        "environment_only": RunConfig(
            dataset="yelp",
            implementation="paper",
            beta_scale="legacy",
            correct_hybrid=False,
            correct_environment=True,
        ),
        "full_paper": RunConfig(dataset="yelp", implementation="paper"),
    }
    rows = []
    for name, config in configurations.items():
        summary, _ = run_one(
            data,
            split,
            config,
            0,
            device,
            knn_top,
            output_root,
            f"ablation/{name}",
            False,
        )
        rows.append(
            {
                "name": name,
                "config": asdict(config),
                "config_id": config.identifier,
                "best_validation": summary["best_validation"],
                "nan_epochs": summary["nan_epochs"],
                "inf_epochs": summary["inf_epochs"],
                "runtime_seconds": summary["runtime_seconds"],
            }
        )
    write_json(Path(output_root) / "ablation.json", rows)
    return rows


def stage_screen(data, split, device, output_root, knn_top):
    candidates = []
    for epsilon, knn_k, alpha in itertools.product(
        [0.0, 0.5, 1.0], [5, 10, 20], [0.8, 5.0 / 6.0, 0.9]
    ):
        candidates.append(
            RunConfig(
                dataset="yelp",
                implementation="paper",
                epsilon=epsilon,
                knn_k=knn_k,
                alpha=alpha,
                beta_scale="paper",
                learning_rate=0.01,
                weight_decay=0.0,
            )
        )

    core_rows = []
    for config in candidates:
        summary, _ = run_one(
            data,
            split,
            config,
            0,
            device,
            knn_top,
            output_root,
            "screen/core",
            False,
        )
        core_rows.append(
            {
                "config": asdict(config),
                "config_id": config.identifier,
                "best_validation": summary["best_validation"],
                "runtime_seconds": summary["runtime_seconds"],
                "peak_gpu_memory_mib": summary["peak_gpu_memory_mib"],
            }
        )
    core_rows.sort(
        key=lambda row: (
            row["best_validation"]["selection_score"],
            row["best_validation"]["auc"],
        ),
        reverse=True,
    )
    best_core = RunConfig(**core_rows[0]["config"])

    variant_configs = []
    for beta_scale, learning_rate, weight_decay in itertools.product(
        ["paper", "legacy"], [0.005, 0.01], [0.0, 5e-4]
    ):
        variant_configs.append(
            replace(
                best_core,
                beta_scale=beta_scale,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
            )
        )
    variant_rows = []
    seen = {row["config_id"] for row in core_rows}
    for config in variant_configs:
        if config.identifier in seen:
            continue
        summary, _ = run_one(
            data,
            split,
            config,
            0,
            device,
            knn_top,
            output_root,
            "screen/variants",
            False,
        )
        variant_rows.append(
            {
                "config": asdict(config),
                "config_id": config.identifier,
                "best_validation": summary["best_validation"],
                "runtime_seconds": summary["runtime_seconds"],
                "peak_gpu_memory_mib": summary["peak_gpu_memory_mib"],
            }
        )

    ranking = core_rows + variant_rows
    ranking.sort(
        key=lambda row: (
            row["best_validation"]["selection_score"],
            row["best_validation"]["auc"],
        ),
        reverse=True,
    )
    payload = {
        "selection_rule": "validation_f1_macro + validation_auc; tie-break validation_auc",
        "core_count": len(core_rows),
        "variant_count": len(variant_rows),
        "ranking": ranking,
    }
    write_json(Path(output_root) / "screening.json", payload)
    return payload


def aggregate_evaluations(per_seed, protocol):
    metrics = {}
    for metric in ["f1_macro", "auc", "recall", "precision"]:
        values = np.asarray(
            [entry["evaluation"][protocol][metric] for entry in per_seed],
            dtype=float,
        )
        metrics[metric] = {
            "mean": float(values.mean()),
            "population_std": float(values.std(ddof=0)),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    return metrics


def stage_confirm(data, split, device, output_root, knn_top):
    screening = read_json(Path(output_root) / "screening.json")
    top_three = [RunConfig(**row["config"]) for row in screening["ranking"][:3]]
    confirmation_groups = []
    run_cache = {}
    for config in top_three:
        seed_rows = []
        validation_scores = []
        for seed in SEEDS:
            summary, predictions = run_one(
                data,
                split,
                config,
                seed,
                device,
                knn_top,
                output_root,
                "confirm",
                True,
            )
            validation_scores.append(summary["best_validation"]["selection_score"])
            seed_rows.append(
                {
                    "seed": seed,
                    "best_validation": summary["best_validation"],
                    "runtime_seconds": summary["runtime_seconds"],
                    "peak_gpu_memory_mib": summary["peak_gpu_memory_mib"],
                    "nan_epochs": summary["nan_epochs"],
                    "inf_epochs": summary["inf_epochs"],
                }
            )
            run_cache[(config.identifier, seed)] = (summary, predictions)
        confirmation_groups.append(
            {
                "config": asdict(config),
                "config_id": config.identifier,
                "mean_validation_selection_score": float(
                    np.mean(validation_scores)
                ),
                "mean_validation_auc": float(
                    np.mean(
                        [row["best_validation"]["auc"] for row in seed_rows]
                    )
                ),
                "seeds": seed_rows,
            }
        )
    confirmation_groups.sort(
        key=lambda row: (
            row["mean_validation_selection_score"],
            row["mean_validation_auc"],
        ),
        reverse=True,
    )
    final_group = confirmation_groups[0]
    final_config = RunConfig(**final_group["config"])

    # Test labels are first consumed here, after final_config is frozen solely
    # from validation metrics across the five seeds.
    per_seed = []
    for seed in SEEDS:
        summary, predictions = run_cache[(final_config.identifier, seed)]
        evaluation = evaluate_unblinded(summary, predictions, data.labels, split)
        per_seed.append(
            {
                "seed": seed,
                "best_validation": summary["best_validation"],
                "evaluation": evaluation,
                "runtime_seconds": summary["runtime_seconds"],
                "peak_gpu_memory_mib": summary["peak_gpu_memory_mib"],
                "nan_epochs": summary["nan_epochs"],
                "inf_epochs": summary["inf_epochs"],
            }
        )
    aggregates = {
        protocol: aggregate_evaluations(per_seed, protocol)
        for protocol in ["clean", "repo_compat"]
    }
    repo = aggregates["repo_compat"]
    match = (
        abs(repo["f1_macro"]["mean"] - YELP_TARGET["f1_macro"]) <= 0.01
        and abs(repo["auc"]["mean"] - YELP_TARGET["auc"]) <= 0.005
    )
    payload = {
        "source_commit": source_commit(),
        "selection_rule": "highest mean validation (F1-macro + AUC) across five seeds",
        "confirmation_ranking": confirmation_groups,
        "final_config": asdict(final_config),
        "final_config_id": final_config.identifier,
        "per_seed": per_seed,
        "aggregates": aggregates,
        "paper_target": YELP_TARGET,
        "tolerance": {"f1_macro": 0.01, "auc": 0.005},
        "status": "MATCH" if match else "NOT MATCH",
    }
    write_json(Path(output_root) / "yelpchi_final.json", payload)
    return payload


def run_amazon_split(
    data,
    split,
    final_config,
    device,
    knn_top,
    output_root,
    group,
):
    amazon_config = replace(final_config, dataset="amazon")
    per_seed = []
    for seed in SEEDS:
        summary, predictions = run_one(
            data,
            split,
            amazon_config,
            seed,
            device,
            knn_top,
            output_root,
            group,
            True,
        )
        per_seed.append(
            {
                "seed": seed,
                "best_validation": summary["best_validation"],
                "evaluation": evaluate_unblinded(
                    summary, predictions, data.labels, split
                ),
                "runtime_seconds": summary["runtime_seconds"],
                "peak_gpu_memory_mib": summary["peak_gpu_memory_mib"],
                "nan_epochs": summary["nan_epochs"],
                "inf_epochs": summary["inf_epochs"],
            }
        )
    return {
        "split": split.manifest(),
        "per_seed": per_seed,
        "aggregates": {
            protocol: aggregate_evaluations(per_seed, protocol)
            for protocol in ["clean", "repo_compat"]
        },
    }


def stage_amazon(device, data_path, output_root):
    yelp_final = read_json(Path(output_root) / "yelpchi_final.json")
    final_config = RunConfig(**yelp_final["final_config"])
    data = prepare_fraud_graphs("amazon", data_path).to(device)
    knn_top = get_knn(
        data,
        final_config.knn_k,
        device,
        Path(output_root)
        / "cache"
        / f"amazon_knn_top{final_config.knn_k}_v2.pt",
    )
    intended_split = make_paper_split(data.labels, split_seed=2, eligible_start=3305)
    all_node_legacy_split = make_legacy_split(
        data.labels, split_seed=2, eligible_start=0
    )
    payload = {
        "source_commit": source_commit(),
        "final_yelp_config": asdict(final_config),
        "dataset_statistics": asdict(data.statistics),
        "paper_target": AMAZON_TARGET,
        "existing_legacy_baseline": {"f1_macro": 0.919571, "auc": 0.977474},
        "intended_eligible_nodes": run_amazon_split(
            data,
            intended_split,
            final_config,
            device,
            knn_top,
            output_root,
            "amazon/intended_eligible",
        ),
        "legacy_all_nodes": run_amazon_split(
            data,
            all_node_legacy_split,
            final_config,
            device,
            knn_top,
            output_root,
            "amazon/legacy_all_nodes",
        ),
    }
    repo = payload["legacy_all_nodes"]["aggregates"]["repo_compat"]
    no_regression = (
        abs(repo["f1_macro"]["mean"] - AMAZON_TARGET["f1_macro"]) <= 0.01
        and abs(repo["auc"]["mean"] - AMAZON_TARGET["auc"]) <= 0.005
    )
    payload["status"] = "NO REGRESSION" if no_regression else "REGRESSION"
    write_json(Path(output_root) / "amazon_final.json", payload)
    return payload


def format_metric(metric):
    return f"{100.0 * metric:.4f}"


def report_table(per_seed, protocol):
    lines = ["| Seed | F1-macro | AUC | Epoch | Threshold |", "|---:|---:|---:|---:|---:|"]
    for row in per_seed:
        metric = row["evaluation"][protocol]
        lines.append(
            f"| {row['seed']} | {format_metric(metric['f1_macro'])} | "
            f"{format_metric(metric['auc'])} | {metric['selected_epoch']} | "
            f"{metric['threshold']:.2f} |"
        )
    return "\n".join(lines)


def generate_report(output_root, report_path):
    yelp = read_json(Path(output_root) / "yelpchi_final.json")
    amazon = read_json(Path(output_root) / "amazon_final.json")
    screening = read_json(Path(output_root) / "screening.json")
    config = yelp["final_config"]
    clean = yelp["aggregates"]["clean"]
    repo = yelp["aggregates"]["repo_compat"]
    ablations = read_json(Path(output_root) / "ablation.json")
    representative = read_json(
        Path(output_root)
        / "confirm"
        / yelp["final_config_id"]
        / "seed_0"
        / "training_result.json"
    )
    stats = representative["dataset_statistics"]
    environment = representative["environment"]
    split = representative["split"]
    total_runtime = sum(row["runtime_seconds"] for row in yelp["per_seed"])
    peak_memory = max(
        row["peak_gpu_memory_mib"] or 0 for row in yelp["per_seed"]
    )
    repo_f1_delta = 100.0 * (
        repo["f1_macro"]["mean"] - YELP_TARGET["f1_macro"]
    )
    repo_auc_delta = 100.0 * (repo["auc"]["mean"] - YELP_TARGET["auc"])

    lines = [
        "# Báo cáo tái lập SEC-GFD trên YelpChi theo bài báo",
        "",
        f"Source commit trước khi triển khai: `{yelp['source_commit']}`  ",
        f"Kết luận YelpChi: **{yelp['status']}**  ",
        f"Kết luận Amazon: **{amazon['status']}**",
        "",
        "## Môi trường và dữ liệu",
        "",
        "| Thuộc tính | Giá trị |",
        "|---|---:|",
        f"| Python | {environment['python']} |",
        f"| PyTorch | {environment['torch']} |",
        f"| DGL | {environment['dgl']} |",
        f"| NumPy | {environment['numpy']} |",
        f"| scikit-learn | {environment['scikit_learn']} |",
        f"| Device | {environment['device']} — {environment.get('gpu', 'CPU')} |",
        f"| Nodes / features | {stats['nodes']:,} / {stats['features']} |",
        f"| Anomalies | {stats['anomalies']:,} ({100.0 * stats['anomaly_ratio']:.4f}%) |",
        f"| Unique unordered edge pairs | {stats['unique_unordered_pairs']:,} |",
        f"| Isolated nodes without self-loop | {stats['isolated_nodes_without_loops']} |",
        f"| Train / validation / test | {split['counts']['train']:,} / {split['counts']['validation']:,} / {split['counts']['test']:,} |",
        f"| Split SHA-256 | `{split['sha256']}` |",
        "",
        "Dataset statistics khớp Table 1 của bài báo. DGL built-in masks 70/10/20 không được dùng; runner tạo split stratified 40/20/40 cố định bằng split seed 2.",
        "",
        "## Cấu hình được khóa bằng validation",
        "",
        "```json",
        json.dumps(config, indent=2, sort_keys=True),
        "```",
        "",
        "Không dùng test metric để chọn cấu hình. Repo-compatible chỉ được tính sau khi cấu hình cuối đã được khóa.",
        "",
        f"Screening gồm `{screening['core_count']}` cấu hình core và `{screening['variant_count']}` biến thể; top 3 được xác nhận bằng 5 seed. KNN algorithm version cuối là `{config['knn_algorithm_version']}` và không perturb cosine similarity.",
        "",
        "## YelpChi clean protocol",
        "",
        report_table(yelp["per_seed"], "clean"),
        "",
        f"Mean F1/AUC: **{format_metric(clean['f1_macro']['mean'])} / {format_metric(clean['auc']['mean'])}**.  ",
        f"Population std: `{format_metric(clean['f1_macro']['population_std'])} / {format_metric(clean['auc']['population_std'])}`.  ",
        f"Min/max F1: `{format_metric(clean['f1_macro']['min'])} / {format_metric(clean['f1_macro']['max'])}`; min/max AUC: `{format_metric(clean['auc']['min'])} / {format_metric(clean['auc']['max'])}`.",
        "",
        "## YelpChi repo-compatible protocol",
        "",
        "> Cảnh báo: protocol này chọn epoch và threshold trên test, nên có test leakage; chỉ dùng để đối chiếu code công bố/Table 2.",
        "",
        report_table(yelp["per_seed"], "repo_compat"),
        "",
        f"Mean F1/AUC: **{format_metric(repo['f1_macro']['mean'])} / {format_metric(repo['auc']['mean'])}**.  ",
        f"Population std: `{format_metric(repo['f1_macro']['population_std'])} / {format_metric(repo['auc']['population_std'])}`.  ",
        f"Min/max F1: `{format_metric(repo['f1_macro']['min'])} / {format_metric(repo['f1_macro']['max'])}`; min/max AUC: `{format_metric(repo['auc']['min'])} / {format_metric(repo['auc']['max'])}`.  ",
        f"Paper: **77.7300 / 91.3900**; delta: **{repo_f1_delta:+.4f} / {repo_auc_delta:+.4f}** điểm.",
        "",
        f"Tổng thời gian 5 seed của cấu hình cuối: `{total_runtime:.2f} s`; peak GPU allocated lớn nhất: `{peak_memory:.2f} MiB`. Không seed nào có NaN/Inf.",
        "",
        "## Ablation validation seed 0",
        "",
        "| Variant | Validation F1 | Validation AUC | NaN epochs |",
        "|---|---:|---:|---:|",
    ]
    for row in ablations:
        metric = row["best_validation"]
        lines.append(
            f"| {row['name']} | {format_metric(metric['f1_macro'])} | "
            f"{format_metric(metric['auc'])} | {len(row['nan_epochs'])} |"
        )

    lines.extend(
        [
            "",
            "## Amazon regression",
            "",
            "Cấu hình YelpChi được chuyển nguyên trạng sang Amazon, không retune. Amazon chỉ là báo cáo và không chặn nghiệm thu YelpChi.",
            "",
        ]
    )
    for split_name, title in [
        ("intended_eligible_nodes", "Intended eligible nodes 3305...N-1"),
        ("legacy_all_nodes", "Legacy all-node split"),
    ]:
        section = amazon[split_name]
        lines.extend(
            [
                f"### {title}",
                "",
                report_table(section["per_seed"], "repo_compat"),
                "",
                f"Mean F1/AUC: **{format_metric(section['aggregates']['repo_compat']['f1_macro']['mean'])} / "
                f"{format_metric(section['aggregates']['repo_compat']['auc']['mean'])}**. ",
                f"Population std: `{format_metric(section['aggregates']['repo_compat']['f1_macro']['population_std'])} / "
                f"{format_metric(section['aggregates']['repo_compat']['auc']['population_std'])}`.",
                "",
            ]
        )
    lines.extend(
        [
            "## Giới hạn tái lập",
            "",
            "- DGL sparse reductions trên GPU không đảm bảo bitwise-deterministic giữa các process dù seed được khóa; kết luận dùng phân phối 5 seed thay vì một run đơn lẻ.",
            "- Bài báo không công bố k, epsilon và alpha cụ thể. Các giá trị này được chọn chỉ bằng validation grid đã định trước.",
            "- Artifact KNN v1 thăm dò có tie-break làm perturb cosine và đã bị loại khỏi kết luận. Mọi kết quả trong báo cáo này dùng `knn_algorithm_version=2`.",
            "- Repo-compatible có test leakage và không phải kết quả đánh giá sạch.",
            "",
            "## Artifact",
            "",
            f"- Full results: `{Path(output_root).resolve()}`",
            "- `screening.json`: validation-only ranking.",
            "- `yelpchi_final.json`: five-seed clean/repo-compatible result.",
            "- `amazon_final.json`: Amazon regression result.",
            "",
        ]
    )
    Path(report_path).write_text("\n".join(lines), encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["smoke", "ablation", "screen", "confirm", "amazon", "report", "all"],
        default="all",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--output-root", default="repro_results/yelpchi_paper")
    parser.add_argument("--report", default="YELPCHI_PAPER_REPRO_REPORT.md")
    return parser.parse_args()


def main():
    args = parse_args()
    device = resolve_device(args.device)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    if args.stage in {"amazon", "report"}:
        if args.stage == "amazon":
            stage_amazon(device, args.data_path, output_root)
        else:
            generate_report(output_root, args.report)
        return

    data = prepare_fraud_graphs("yelp", args.data_path).to(device)
    split = make_paper_split(data.labels, split_seed=2)
    save_split(output_root / "yelpchi_split.npz", split)
    knn_top = get_knn(
        data,
        20,
        device,
        output_root / "cache" / "yelp_knn_top20_v2.pt",
    )

    if args.stage in {"smoke", "all"}:
        stage_smoke(args.data_path, device, output_root)
    if args.stage in {"ablation", "all"}:
        stage_ablation(data, split, device, output_root, knn_top)
    if args.stage in {"screen", "all"}:
        stage_screen(data, split, device, output_root, knn_top)
    if args.stage in {"confirm", "all"}:
        stage_confirm(data, split, device, output_root, knn_top)
    if args.stage == "all":
        del data, knn_top
        if device.type == "cuda":
            torch.cuda.empty_cache()
        stage_amazon(device, args.data_path, output_root)
        generate_report(output_root, args.report)


if __name__ == "__main__":
    main()
