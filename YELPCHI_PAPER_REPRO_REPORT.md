# Báo cáo tái lập SEC-GFD trên YelpChi theo bài báo

Source commit trước khi triển khai: `97faa51145ed1fbcbdc67cc5d399490da9a9797a`  
Kết luận YelpChi: **NOT MATCH**  
Kết luận Amazon: **NO REGRESSION**

## Môi trường và dữ liệu

| Thuộc tính | Giá trị |
|---|---:|
| Python | 3.9.25 |
| PyTorch | 2.0.1+cu118 |
| DGL | 1.1.2+cu118 |
| NumPy | 1.24.4 |
| scikit-learn | 1.3.2 |
| Device | cuda:0 — NVIDIA GeForce RTX 3050 Laptop GPU |
| Nodes / features | 45,954 / 32 |
| Anomalies | 6,677 (14.5297%) |
| Unique unordered edge pairs | 3,846,979 |
| Isolated nodes without self-loop | 13 |
| Train / validation / test | 18,381 / 9,191 / 18,382 |
| Split SHA-256 | `f4bb698c36449cf3014e5d9f27387eb6ab607d8be7e703876cfee3d59109dc68` |

Dataset statistics khớp Table 1 của bài báo. DGL built-in masks 70/10/20 không được dùng; runner tạo split stratified 40/20/40 cố định bằng split seed 2.

## Cấu hình được khóa bằng validation

```json
{
  "alpha": 0.9,
  "beta_scale": "legacy",
  "correct_environment": null,
  "correct_hybrid": null,
  "dataset": "yelp",
  "environment_hops": 2,
  "epochs": 100,
  "epsilon": 1.0,
  "hidden_dim": 64,
  "implementation": "paper",
  "knn_algorithm_version": 2,
  "knn_k": 10,
  "learning_rate": 0.005,
  "legacy_lambda": 0.2,
  "order": 2,
  "weight_decay": 0.0005
}
```

Không dùng test metric để chọn cấu hình. Repo-compatible chỉ được tính sau khi cấu hình cuối đã được khóa.

Screening gồm `27` cấu hình core và `7` biến thể; top 3 được xác nhận bằng 5 seed. KNN algorithm version cuối là `2` và không perturb cosine similarity.

## YelpChi clean protocol

| Seed | F1-macro | AUC | Epoch | Threshold |
|---:|---:|---:|---:|---:|
| 0 | 71.4723 | 84.3419 | 99 | 0.70 |
| 1 | 70.1275 | 83.4387 | 98 | 0.75 |
| 2 | 71.3683 | 84.1081 | 99 | 0.70 |
| 3 | 71.7180 | 84.2129 | 98 | 0.65 |
| 4 | 70.3256 | 83.8354 | 99 | 0.60 |

Mean F1/AUC: **71.0023 / 83.9874**.  
Population std: `0.6466 / 0.3210`.  
Min/max F1: `70.1275 / 71.7180`; min/max AUC: `83.4387 / 84.3419`.

## YelpChi repo-compatible protocol

> Cảnh báo: protocol này chọn epoch và threshold trên test, nên có test leakage; chỉ dùng để đối chiếu code công bố/Table 2.

| Seed | F1-macro | AUC | Epoch | Threshold |
|---:|---:|---:|---:|---:|
| 0 | 71.5488 | 84.3144 | 96 | 0.70 |
| 1 | 70.4137 | 83.4282 | 99 | 0.70 |
| 2 | 71.3683 | 84.1081 | 99 | 0.70 |
| 3 | 71.7331 | 84.2370 | 96 | 0.65 |
| 4 | 70.4239 | 83.8354 | 99 | 0.65 |

Mean F1/AUC: **71.0976 / 83.9846**.  
Population std: `0.5661 / 0.3224`.  
Min/max F1: `70.4137 / 71.7331`; min/max AUC: `83.4282 / 84.3144`.  
Paper: **77.7300 / 91.3900**; delta: **-6.6324 / -7.4054** điểm.

Tổng thời gian 5 seed của cấu hình cuối: `140.38 s`; peak GPU allocated lớn nhất: `1283.17 MiB`. Không seed nào có NaN/Inf.

## Ablation validation seed 0

| Variant | Validation F1 | Validation AUC | NaN epochs |
|---|---:|---:|---:|
| legacy | 70.3642 | 82.9233 | 0 |
| hybrid_only | 71.6383 | 83.5386 | 0 |
| environment_only | 68.7936 | 81.7808 | 0 |
| full_paper | 71.1811 | 83.1639 | 0 |

## Amazon regression

Cấu hình YelpChi được chuyển nguyên trạng sang Amazon, không retune. Amazon chỉ là báo cáo và không chặn nghiệm thu YelpChi.

### Intended eligible nodes 3305...N-1

| Seed | F1-macro | AUC | Epoch | Threshold |
|---:|---:|---:|---:|---:|
| 0 | 92.6013 | 97.8029 | 92 | 0.85 |
| 1 | 93.2274 | 97.6968 | 77 | 0.60 |
| 2 | 93.0141 | 97.8112 | 67 | 0.90 |
| 3 | 92.8920 | 97.7966 | 99 | 0.90 |
| 4 | 92.7926 | 97.6507 | 97 | 0.90 |

Mean F1/AUC: **92.9055 / 97.7516**. 
Population std: `0.2102 / 0.0654`.

### Legacy all-node split

| Seed | F1-macro | AUC | Epoch | Threshold |
|---:|---:|---:|---:|---:|
| 0 | 92.0892 | 98.3092 | 90 | 0.90 |
| 1 | 92.1816 | 98.2696 | 96 | 0.90 |
| 2 | 92.0955 | 98.1850 | 79 | 0.95 |
| 3 | 91.8476 | 98.0292 | 65 | 0.95 |
| 4 | 91.8476 | 97.4545 | 65 | 0.90 |

Mean F1/AUC: **92.0123 / 98.0495**. 
Population std: `0.1384 / 0.3126`.

## Giới hạn tái lập

- DGL sparse reductions trên GPU không đảm bảo bitwise-deterministic giữa các process dù seed được khóa; kết luận dùng phân phối 5 seed thay vì một run đơn lẻ.
- Bài báo không công bố k, epsilon và alpha cụ thể. Các giá trị này được chọn chỉ bằng validation grid đã định trước.
- Artifact KNN v1 thăm dò có tie-break làm perturb cosine và đã bị loại khỏi kết luận. Mọi kết quả trong báo cáo này dùng `knn_algorithm_version=2`.
- Repo-compatible có test leakage và không phải kết quả đánh giá sạch.

## Artifact

- [End-to-end workflow and interpretation](SEC_GFD_REPRODUCTION_WORKFLOW.md)
- Raw results are generated locally under `repro_results/yelpchi_paper/` and are git-ignored, so they are not included in the GitHub branch.
- The local result directory contains `screening.json`, `yelpchi_final.json`, `amazon_final.json` and per-seed prediction artifacts after running the experiment runner.
