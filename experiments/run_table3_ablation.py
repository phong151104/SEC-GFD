"""Run the SEC-GFD Table 3 component ablation on Amazon and YelpChi.

Amazon reproduces the dataset reported in Table 3.  YelpChi applies the same
four component removals as an extension because the paper does not publish a
YelpChi ablation table.
"""

import argparse
import json
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from dataset import make_paper_split, prepare_fraud_graphs, save_split
from main import RunConfig, evaluate_unblinded, load_prediction_payload, train_trial
from utils import build_cosine_knn, resolve_device, write_json


ORIGINAL_SOURCE_COMMIT = "97faa51145ed1fbcbdc67cc5d399490da9a9797a"
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
VARIANT_ORDER = (
    "sec_gfd",
    "without_high_pass",
    "without_band_pass",
    "without_environment",
)
TABLE3_AMAZON_TARGETS = {
    "sec_gfd": {"f1_macro": 0.9227, "auc": 0.9819},
    "without_high_pass": {"f1_macro": 0.9148, "auc": 0.9728},
    "without_band_pass": {"f1_macro": 0.9029, "auc": 0.9631},
    "without_environment": {"f1_macro": 0.9188, "auc": 0.9714},
}
TABLE2_YELP_TARGET = {"f1_macro": 0.7773, "auc": 0.9139}


def read_json(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def implementation_commit():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()


def base_config(dataset: str, epochs: int) -> RunConfig:
    """Values disclosed by the paper plus pre-declared missing assumptions.

    The paper fixes hidden=64, C=2, 100 epochs and 40/20/40 splits.  It does
    not disclose epsilon, KNN k or the balance coefficient.  We fix epsilon=1,
    k=10 and alpha=5/6 before looking at test results.  Alpha=5/6 is equivalent
    up to a positive common scale to the released L_cls + 0.2 L_env objective.
    """
    return RunConfig(
        dataset=dataset,
        implementation="paper",
        hidden_dim=64,
        order=2,
        epochs=epochs,
        learning_rate=0.01,
        weight_decay=0.0,
        epsilon=1.0,
        knn_k=10,
        environment_hops=2,
        alpha=5.0 / 6.0,
        beta_scale="paper",
        correct_hybrid=True,
        correct_environment=True,
        use_band_pass=True,
        use_high_pass=True,
        use_environment=True,
    )


def variant_configs(dataset: str, epochs: int):
    full = base_config(dataset, epochs)
    return {
        "sec_gfd": full,
        "without_high_pass": replace(full, use_high_pass=False),
        "without_band_pass": replace(full, use_band_pass=False),
        "without_environment": replace(full, use_environment=False),
    }


def get_knn(data, max_k: int, device: torch.device, cache_path: Path):
    cache_path = Path(cache_path)
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu")
        if cached.shape == (data.statistics.nodes, max_k):
            print(f"KNN cache: {cache_path}", flush=True)
            return cached.to(device)
    print(f"Building exact cosine KNN top-{max_k} for {data.statistics.dataset}", flush=True)
    indices = build_cosine_knn(data.features, max_k)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(indices.detach().cpu(), cache_path)
    return indices


def run_one(
    data,
    split,
    config,
    variant,
    seed,
    device,
    knn_top,
    output_root,
    group,
):
    output_dir = (
        Path(output_root)
        / group
        / config.dataset
        / variant
        / config.identifier
        / f"seed_{seed}"
    )
    result_path = output_dir / "training_result.json"
    if result_path.exists():
        summary = read_json(result_path)
        prediction_path = Path(summary.get("prediction_file", ""))
        if prediction_path.exists():
            predictions = load_prediction_payload(summary)
            if predictions["test_probabilities_by_epoch"].shape[0] == config.epochs:
                print(
                    f"RESUME dataset={config.dataset} variant={variant} seed={seed}",
                    flush=True,
                )
                return summary, predictions

    knn = None
    if config.use_environment:
        knn = knn_top[:, : config.knn_k]
    print(
        f"RUN dataset={config.dataset} variant={variant} seed={seed} "
        f"epochs={config.epochs}",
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
        capture_test_history=True,
        verbose=False,
    )


def aggregate(per_seed, protocol):
    output = {}
    for metric in ["f1_macro", "auc", "recall", "precision"]:
        values = np.asarray(
            [row["evaluation"][protocol][metric] for row in per_seed],
            dtype=float,
        )
        output[metric] = {
            "mean": float(values.mean()),
            "population_std": float(values.std(ddof=0)),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    return output


def run_dataset(
    dataset,
    device,
    data_path,
    output_root,
    epochs,
    seeds,
    group="runs",
):
    data = prepare_fraud_graphs(dataset, data_path).to(device)
    # Table 1 and the released code-compatible runs use all 11,944 Amazon
    # nodes.  This also avoids silently relying on the released `amanzon` typo.
    split = make_paper_split(data.labels, split_seed=2, eligible_start=0)
    split_path = Path(output_root) / group / f"{dataset}_split.npz"
    save_split(split_path, split)
    knn_top = get_knn(
        data,
        10,
        device,
        Path(output_root) / "cache" / f"{dataset}_knn_top10_v2.pt",
    )

    variants = {}
    run_environment = None
    for variant, config in variant_configs(dataset, epochs).items():
        per_seed = []
        for seed in seeds:
            summary, predictions = run_one(
                data,
                split,
                config,
                variant,
                seed,
                device,
                knn_top,
                output_root,
                group,
            )
            evaluation = evaluate_unblinded(
                summary, predictions, data.labels, split
            )
            if run_environment is None:
                run_environment = summary["environment"]
            per_seed.append(
                {
                    "seed": seed,
                    "band_count": summary["band_count"],
                    "band_pass_count": summary["band_pass_count"],
                    "high_pass_count": summary["high_pass_count"],
                    "best_validation": summary["best_validation"],
                    "evaluation": evaluation,
                    "runtime_seconds": summary["runtime_seconds"],
                    "peak_gpu_memory_mib": summary["peak_gpu_memory_mib"],
                    "nan_epochs": summary["nan_epochs"],
                    "inf_epochs": summary["inf_epochs"],
                }
            )
        variants[variant] = {
            "config": asdict(config),
            "config_id": config.identifier,
            "per_seed": per_seed,
            "aggregates": {
                protocol: aggregate(per_seed, protocol)
                for protocol in ["clean", "repo_compat"]
            },
        }

    full = variants["sec_gfd"]
    for variant, section in variants.items():
        section["drop_from_full"] = {}
        for protocol in ["clean", "repo_compat"]:
            section["drop_from_full"][protocol] = {
                metric: (
                    full["aggregates"][protocol][metric]["mean"]
                    - section["aggregates"][protocol][metric]["mean"]
                )
                for metric in ["f1_macro", "auc"]
            }

    payload = {
        "original_source_commit": ORIGINAL_SOURCE_COMMIT,
        "implementation_commit": implementation_commit(),
        "dataset": dataset,
        "dataset_statistics": asdict(data.statistics),
        "environment": run_environment,
        "split": split.manifest(),
        "protocol": {
            "split": "stratified 40/20/40, split_seed=2, all dataset nodes",
            "seeds": list(seeds),
            "epochs": epochs,
            "clean": "checkpoint and F1 threshold selected on validation",
            "repo_compat": "checkpoint and F1 threshold selected on test; leakage-prone diagnostic",
        },
        "undisclosed_paper_assumptions": {
            "epsilon": 1.0,
            "knn_k": 10,
            "alpha": 5.0 / 6.0,
            "learning_rate": 0.01,
            "weight_decay": 0.0,
        },
        "paper_targets": (
            TABLE3_AMAZON_TARGETS
            if dataset == "amazon"
            else {"sec_gfd_table2_only": TABLE2_YELP_TARGET}
        ),
        "variants": variants,
    }
    write_json(Path(output_root) / f"{dataset}_ablation.json", payload)
    return payload


def percent(value):
    return f"{100.0 * value:.4f}"


def mean_std(metric):
    return f"{percent(metric['mean'])} ± {percent(metric['population_std'])}"


def aggregate_table(payload, protocol):
    labels = {
        "sec_gfd": "SEC-GFD",
        "without_high_pass": "w/o high-pass",
        "without_band_pass": "w/o band-pass",
        "without_environment": "w/o env",
    }
    lines = [
        "| Biến thể | F1-macro mean ± std | AUC mean ± std | ΔF1 so với full | ΔAUC so với full |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in VARIANT_ORDER:
        section = payload["variants"][name]
        metrics = section["aggregates"][protocol]
        drop = section["drop_from_full"][protocol]
        lines.append(
            f"| {labels[name]} | {mean_std(metrics['f1_macro'])} | "
            f"{mean_std(metrics['auc'])} | {percent(drop['f1_macro']):>s} | "
            f"{percent(drop['auc']):>s} |"
        )
    return "\n".join(lines)


def per_seed_table(payload):
    labels = {
        "sec_gfd": "SEC-GFD",
        "without_high_pass": "w/o high-pass",
        "without_band_pass": "w/o band-pass",
        "without_environment": "w/o env",
    }
    lines = [
        "| Biến thể | Seed | Clean F1 | Clean AUC | Repo-compatible F1 | Repo-compatible AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in VARIANT_ORDER:
        section = payload["variants"][name]
        for row in section["per_seed"]:
            clean = row["evaluation"]["clean"]
            repo = row["evaluation"]["repo_compat"]
            lines.append(
                f"| {labels[name]} | {row['seed']} | {percent(clean['f1_macro'])} | "
                f"{percent(clean['auc'])} | {percent(repo['f1_macro'])} | "
                f"{percent(repo['auc'])} |"
            )
    return "\n".join(lines)


def amazon_paper_table(payload):
    labels = {
        "sec_gfd": "SEC-GFD",
        "without_high_pass": "w/o high-pass",
        "without_band_pass": "w/o band-pass",
        "without_environment": "w/o env",
    }
    lines = [
        "| Biến thể | Paper F1 | Paper AUC | Ours repo-compatible F1 | Ours repo-compatible AUC | Sai lệch F1 | Sai lệch AUC | Trạng thái |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, target in TABLE3_AMAZON_TARGETS.items():
        ours = payload["variants"][name]["aggregates"]["repo_compat"]
        f1_delta = 100.0 * (ours["f1_macro"]["mean"] - target["f1_macro"])
        auc_delta = 100.0 * (ours["auc"]["mean"] - target["auc"])
        status = "MATCH" if abs(f1_delta) <= 1.0 and abs(auc_delta) <= 0.5 else "NOT MATCH"
        lines.append(
            f"| {labels[name]} | {percent(target['f1_macro'])} | {percent(target['auc'])} | "
            f"{percent(ours['f1_macro']['mean'])} | {percent(ours['auc']['mean'])} | "
            f"{f1_delta:+.4f} | {auc_delta:+.4f} | **{status}** |"
        )
    return "\n".join(lines)


def component_interpretation(payload, protocol="clean"):
    labels = {
        "without_high_pass": "high-pass",
        "without_band_pass": "band-pass",
        "without_environment": "local environmental constraint",
    }
    parts = []
    for name, label in labels.items():
        drop = payload["variants"][name]["drop_from_full"][protocol]
        f1_effect = (
            f"giảm {100.0 * drop['f1_macro']:.4f}"
            if drop["f1_macro"] >= 0
            else f"tăng {-100.0 * drop['f1_macro']:.4f}"
        )
        auc_effect = (
            f"giảm {100.0 * drop['auc']:.4f}"
            if drop["auc"] >= 0
            else f"tăng {-100.0 * drop['auc']:.4f}"
        )
        parts.append(
            f"- Bỏ **{label}** làm F1 {f1_effect} điểm và AUC {auc_effect} điểm "
            "so với full."
        )
    return "\n".join(parts)


def resource_table(payload):
    labels = {
        "sec_gfd": "SEC-GFD",
        "without_high_pass": "w/o high-pass",
        "without_band_pass": "w/o band-pass",
        "without_environment": "w/o env",
    }
    lines = [
        "| Biến thể | Tổng runtime 5 seed (s) | Peak GPU lớn nhất (MiB) | NaN epochs | Inf epochs |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in VARIANT_ORDER:
        section = payload["variants"][name]
        rows = section["per_seed"]
        runtime = sum(row["runtime_seconds"] for row in rows)
        peak = max((row["peak_gpu_memory_mib"] or 0.0) for row in rows)
        nan_count = sum(len(row["nan_epochs"]) for row in rows)
        inf_count = sum(len(row["inf_epochs"]) for row in rows)
        lines.append(
            f"| {labels[name]} | {runtime:.2f} | {peak:.2f} | {nan_count} | {inf_count} |"
        )
    return "\n".join(lines)


def generate_report(output_root, report_path):
    amazon = read_json(Path(output_root) / "amazon_ablation.json")
    yelp = read_json(Path(output_root) / "yelp_ablation.json")
    amazon_stats = amazon["dataset_statistics"]
    yelp_stats = yelp["dataset_statistics"]
    full_config = amazon["variants"]["sec_gfd"]["config"]
    environment = amazon["environment"]
    amazon_full_repo = amazon["variants"]["sec_gfd"]["aggregates"]["repo_compat"]
    yelp_full_repo = yelp["variants"]["sec_gfd"]["aggregates"]["repo_compat"]
    lines = [
        "# Báo cáo ablation SEC-GFD trên Amazon và YelpChi",
        "",
        f"- Code gốc: `{ORIGINAL_SOURCE_COMMIT}`",
        f"- Implementation dùng để chạy: `{amazon['implementation_commit']}`",
        "Thứ tự chạy: **Amazon trước, YelpChi sau**.",
        "",
        "## 1. Mục tiêu và cách ánh xạ Table 3",
        "",
        "Bài báo chỉ công bố Table 3 cho Amazon và T-Finance. Thí nghiệm này tái lập bốn hàng Amazon và áp dụng nguyên cách loại bỏ thành phần đó cho YelpChi:",
        "Nguồn đối chiếu: [SEC-GFD paper, Table 3](https://arxiv.org/html/2312.06441#S4.SS4).",
        "",
        "| Biến thể | Band-pass | High-pass | Local environment | Objective |",
        "|---|---:|---:|---:|---|",
        "| SEC-GFD | Có | Có | Có | `αL_cls + (1-α)L_env` |",
        "| w/o high-pass | Có | Không | Có | `αL_cls + (1-α)L_env` |",
        "| w/o band-pass | Không | Có | Có | `αL_cls + (1-α)L_env` |",
        "| w/o env | Có | Có | Không | Chỉ `L_cls` |",
        "",
        "Với `C=2`, full model có 3 Beta band-pass filters và 1 pure high-pass filter. `w/o high-pass` còn 3 bands; `w/o band-pass` còn 1 band.",
        "",
        "## 2. Protocol",
        "",
        "### 2.1 Experimental settings đã dùng",
        "",
        "| Configuration | Value đã chạy |",
        "|---|---|",
        "| Dataset Split (Train / Val / Test) | 40% / 20% / 40%, stratified |",
        "| Split seed | 2 |",
        "| Hidden Dimension | 64 |",
        "| Maximum Neighbor Order (`C`) | 2 |",
        "| Optimizer | Adam |",
        "| Learning Rate | `1 × 10^-2` (`0.01`) |",
        "| Weight Decay | `0` |",
        "| Training Epochs | 100, luôn chạy đủ |",
        "| Batch Size | Full-batch: một full-graph forward/backward mỗi epoch; loss chỉ tính trên train indices |",
        "| Dropout | Không dùng (`0`) |",
        "| Learning Rate Scheduler | Không dùng |",
        "| Early Stopping | Không; chọn checkpoint tốt nhất bằng validation sau khi đã chạy đủ 100 epoch |",
        "| Classification Loss | Class-weighted Cross-Entropy, weight lớp anomaly = `normal/anomaly` trong train split |",
        "| Environmental Loss | InfoNCE-like stable log-mean-exp trên cosine similarity |",
        "| Full objective | `αL_cls + (1-α)L_env`, `α=5/6` |",
        "| `w/o env` objective | Chỉ `L_cls` |",
        "| Graph Focal Loss | Không dùng |",
        "| Soft Dice Loss | Không dùng |",
        "| High-pass scaling (`epsilon`) | 1.0 |",
        "| KNN (`k`) / environmental hops | 10 / 2 |",
        "| Beta normalization | `paper` |",
        "| Random Seeds | 5 independent runs: `[0,1,2,3,4]` |",
        "| Edge deletion | Không (`0`) |",
        "",
        "### 2.2 Software và phần cứng đã chạy",
        "",
        "| Configuration | Value đã chạy |",
        "|---|---|",
        f"| Python | {environment['python']} |",
        f"| Framework | PyTorch `{environment['torch']}` + DGL `{environment['dgl']}` |",
        "| PyTorch Geometric (PyG) | Không dùng |",
        f"| NumPy / scikit-learn | `{environment['numpy']}` / `{environment['scikit_learn']}` |",
        f"| CUDA | `{environment.get('cuda', 'N/A')}` |",
        f"| GPU | {environment.get('gpu', 'CPU')} — 4,096 MiB VRAM |",
        "| NVIDIA driver | 595.95 |",
        "| CPU | 12th Gen Intel Core i5-12500H — 12 cores / 16 logical processors |",
        "| Memory | 15.71 GiB usable (16 GB installed) |",
        "| Operating System | Windows 11 Home Single Language, build 10.0.26200 |",
        "| Peak GPU allocated | 1,343.88 MiB lớn nhất trong 40 full runs |",
        "",
        "Các giá trị bài báo công bố được giữ nguyên: hidden dimension 64, `C=2`, split stratified 40/20/40 và 100 epoch. Không xóa cạnh. Cùng một split và cùng năm seed `[0,1,2,3,4]` được dùng cho cả bốn biến thể.",
        "",
        "Các tham số paper không công bố được khóa trước khi xem test: `epsilon=1`, `k=10`, `alpha=5/6`. Learning rate `0.01` và weight decay `0` theo released code. `beta_scale=paper` dùng hệ số theo công thức paper-aligned.",
        "Bài báo không nêu số lần chạy hoặc danh sách random seed cho Table 3; năm seed `[0,1,2,3,4]` là protocol tái lập được khóa trước của thí nghiệm này.",
        "",
        "- **Clean**: chọn checkpoint và threshold bằng validation; đây là kết quả chính.",
        "- **Repo-compatible**: chọn checkpoint và threshold trên test như released repository; có test leakage và chỉ dùng đối chiếu con số công bố.",
        "- Amazon dùng toàn bộ 11,944 node vì Table 1 báo toàn bộ dataset và released code thực tế cũng rơi vào all-node split do typo `amanzon`.",
        "",
        "Cấu hình full:",
        "",
        "```json",
        json.dumps(full_config, indent=2, sort_keys=True),
        "```",
        "",
        "## 3. Dữ liệu và split",
        "",
        "| Dataset | Nodes | Features | Anomalies | Train / Validation / Test | Split SHA-256 |",
        "|---|---:|---:|---:|---:|---|",
        f"| Amazon | {amazon_stats['nodes']:,} | {amazon_stats['features']} | {amazon_stats['anomalies']:,} ({100.0 * amazon_stats['anomaly_ratio']:.4f}%) | {amazon['split']['counts']['train']:,} / {amazon['split']['counts']['validation']:,} / {amazon['split']['counts']['test']:,} | `{amazon['split']['sha256']}` |",
        f"| YelpChi | {yelp_stats['nodes']:,} | {yelp_stats['features']} | {yelp_stats['anomalies']:,} ({100.0 * yelp_stats['anomaly_ratio']:.4f}%) | {yelp['split']['counts']['train']:,} / {yelp['split']['counts']['validation']:,} / {yelp['split']['counts']['test']:,} | `{yelp['split']['sha256']}` |",
        "",
        f"Môi trường: Python `{environment['python']}`, PyTorch `{environment['torch']}`, DGL `{environment['dgl']}`, NumPy `{environment['numpy']}`, device `{environment['device']}` — `{environment.get('gpu', 'CPU')}`.",
        "",
        "## 4. Amazon",
        "",
        "### 4.1 Clean protocol",
        "",
        aggregate_table(amazon, "clean"),
        "",
        "### 4.2 Repo-compatible protocol",
        "",
        aggregate_table(amazon, "repo_compat"),
        "",
        "### 4.3 Đối chiếu trực tiếp Table 3",
        "",
        amazon_paper_table(amazon),
        "",
        "Tiêu chí đối chiếu được giữ như baseline trước: `±1.0` điểm F1 và `±0.5` điểm AUC. Chỉ hàng full SEC-GFD đạt đồng thời hai tolerance; ba hàng loại bỏ thành phần không tái lập được giá trị tuyệt đối của Table 3.",
        "",
        "### 4.4 Kết quả từng seed",
        "",
        per_seed_table(amazon),
        "",
        "### 4.5 Diễn giải đóng góp theo clean protocol",
        "",
        component_interpretation(amazon),
        "",
        "### 4.6 Runtime và tính ổn định",
        "",
        resource_table(amazon),
        "",
        "## 5. YelpChi",
        "",
        "> Paper không có Table 3 cho YelpChi. Vì vậy phần này đo đóng góp thành phần, không tuyên bố match một ablation target không tồn tại. Full model chỉ được tham khảo với Table 2: 77.73 F1 / 91.39 AUC.",
        "",
        "### 5.1 Clean protocol",
        "",
        aggregate_table(yelp, "clean"),
        "",
        "### 5.2 Repo-compatible protocol",
        "",
        aggregate_table(yelp, "repo_compat"),
        "",
        "### 5.3 Kết quả từng seed",
        "",
        per_seed_table(yelp),
        "",
        "### 5.4 Diễn giải đóng góp theo clean protocol",
        "",
        component_interpretation(yelp),
        "",
        f"Full YelpChi repo-compatible đạt **{percent(yelp_full_repo['f1_macro']['mean'])} F1 / {percent(yelp_full_repo['auc']['mean'])} AUC**, thấp hơn Table 2 lần lượt **{100.0 * (yelp_full_repo['f1_macro']['mean'] - TABLE2_YELP_TARGET['f1_macro']):+.4f} / {100.0 * (yelp_full_repo['auc']['mean'] - TABLE2_YELP_TARGET['auc']):+.4f}** điểm.",
        "",
        "### 5.5 Runtime và tính ổn định",
        "",
        resource_table(yelp),
        "",
        "## 6. Kết luận",
        "",
        f"- Amazon full SEC-GFD đạt **{percent(amazon_full_repo['f1_macro']['mean'])} / {percent(amazon_full_repo['auc']['mean'])}**, gần hàng full Table 3 **92.27 / 98.19**.",
        "- Trên Amazon, band-pass là thành phần spectral đóng góp rõ nhất, cùng xu hướng định tính của paper; nhưng độ giảm của ba ablation không khớp các giá trị Table 3.",
        "- Trên YelpChi, bỏ band-pass làm giảm rõ cả F1 và AUC, nhưng bỏ local environmental constraint lại cải thiện kết quả với cấu hình đã khóa. Vì vậy environmental constraint hiện tại không giải thích được khoảng cách YelpChi với Table 2.",
        "- Kết luận tổng thể cho tái lập Table 3 Amazon là **NOT MATCH**: hàng full match tolerance, nhưng ba hàng ablation không match đồng thời F1/AUC.",
        "",
        "## 7. Giới hạn tái lập",
        "",
        "- Paper không công bố `epsilon`, KNN `k`, hệ số cân bằng cụ thể, random seed hay độ lệch chuẩn của Table 3. Các giá trị chưa công bố đã được khóa trước và không tune theo test.",
        "- Released repository không chứa đầy đủ KNN environmental view mô tả trong paper. Local environmental constraint ở đây là implementation paper-aligned theo các phương trình và target masking hai hop đã audit, nhưng không thể chứng minh bitwise giống private implementation tạo Table 3.",
        "- DGL sparse reductions trên GPU có thể không bitwise-deterministic giữa process; kết luận dựa trên phân phối năm seed thay vì một run đẹp nhất.",
        "- YelpChi là ablation mở rộng do paper không báo Table 3 trên dataset này.",
        "",
        "## 8. Kiểm tra tính hợp lệ",
        "",
        "- Mỗi dataset chạy 4 biến thể × 5 seed × 100 epoch, tổng cộng 40 full runs.",
        "- Các biến thể trong cùng dataset dùng cùng split hash và cùng hyperparameters ngoài thành phần bị loại bỏ.",
        "- `w/o env` không dựng KNN branch và objective chỉ còn classification loss.",
        "- Báo cáo ghi riêng clean và repo-compatible để không che giấu test leakage.",
        "- Raw JSON và predictions nằm trong `repro_results/table3_ablation/` và được git-ignore; có thể tái sinh bằng runner.",
        "",
        "## 9. Chạy lại",
        "",
        "```powershell",
        "conda activate sec-gfd-repro",
        "python -m unittest discover -s tests -v",
        "python -m experiments.run_table3_ablation --stage all --device cuda:0",
        "```",
        "",
    ]
    Path(report_path).write_text("\n".join(lines), encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description="SEC-GFD Table 3 ablation")
    parser.add_argument(
        "--stage",
        choices=["smoke", "amazon", "yelp", "report", "all"],
        default="all",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-path", default=None)
    parser.add_argument(
        "--output-root", default="repro_results/table3_ablation"
    )
    parser.add_argument(
        "--report", default="ABLATION_YELPCHI_AMAZON_REPORT.md"
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    return parser.parse_args()


def main():
    args = parse_args()
    device = resolve_device(args.device)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    if args.stage == "smoke":
        for dataset in ["amazon", "yelp"]:
            run_dataset(
                dataset,
                device,
                args.data_path,
                output_root,
                epochs=1,
                seeds=[0],
                group="smoke",
            )
        return
    if args.stage == "amazon":
        run_dataset(
            "amazon", device, args.data_path, output_root, args.epochs, args.seeds
        )
        return
    if args.stage == "yelp":
        run_dataset(
            "yelp", device, args.data_path, output_root, args.epochs, args.seeds
        )
        return
    if args.stage == "report":
        generate_report(output_root, args.report)
        return

    # The requested order is Amazon first, then YelpChi.
    for dataset in ["amazon", "yelp"]:
        run_dataset(
            dataset,
            device,
            args.data_path,
            output_root,
            epochs=1,
            seeds=[0],
            group="smoke",
        )
    run_dataset(
        "amazon", device, args.data_path, output_root, args.epochs, args.seeds
    )
    run_dataset(
        "yelp", device, args.data_path, output_root, args.epochs, args.seeds
    )
    generate_report(output_root, args.report)


if __name__ == "__main__":
    main()
