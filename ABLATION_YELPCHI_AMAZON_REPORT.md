# Báo cáo ablation SEC-GFD trên Amazon và YelpChi

- Code gốc: `97faa51145ed1fbcbdc67cc5d399490da9a9797a`
- Implementation dùng để chạy: `803756349ac23131658b4a4baf75a8a9f511cc0f`
Thứ tự chạy: **Amazon trước, YelpChi sau**.

## 1. Mục tiêu và cách ánh xạ Table 3

Bài báo chỉ công bố Table 3 cho Amazon và T-Finance. Thí nghiệm này tái lập bốn hàng Amazon và áp dụng nguyên cách loại bỏ thành phần đó cho YelpChi:
Nguồn đối chiếu: [SEC-GFD paper, Table 3](https://arxiv.org/html/2312.06441#S4.SS4).

| Biến thể | Band-pass | High-pass | Local environment | Objective |
|---|---:|---:|---:|---|
| SEC-GFD | Có | Có | Có | `αL_cls + (1-α)L_env` |
| w/o high-pass | Có | Không | Có | `αL_cls + (1-α)L_env` |
| w/o band-pass | Không | Có | Có | `αL_cls + (1-α)L_env` |
| w/o env | Có | Có | Không | Chỉ `L_cls` |

Với `C=2`, full model có 3 Beta band-pass filters và 1 pure high-pass filter. `w/o high-pass` còn 3 bands; `w/o band-pass` còn 1 band.

## 2. Protocol

### 2.1 Experimental settings đã dùng

| Configuration | Value đã chạy |
|---|---|
| Dataset Split (Train / Val / Test) | 40% / 20% / 40%, stratified |
| Split seed | 2 |
| Hidden Dimension | 64 |
| Maximum Neighbor Order (`C`) | 2 |
| Optimizer | Adam |
| Learning Rate | `1 × 10^-2` (`0.01`) |
| Weight Decay | `0` |
| Training Epochs | 100, luôn chạy đủ |
| Batch Size | Full-batch: một full-graph forward/backward mỗi epoch; loss chỉ tính trên train indices |
| Dropout | Không dùng (`0`) |
| Learning Rate Scheduler | Không dùng |
| Early Stopping | Không; chọn checkpoint tốt nhất bằng validation sau khi đã chạy đủ 100 epoch |
| Classification Loss | Class-weighted Cross-Entropy, weight lớp anomaly = `normal/anomaly` trong train split |
| Environmental Loss | InfoNCE-like stable log-mean-exp trên cosine similarity |
| Full objective | `αL_cls + (1-α)L_env`, `α=5/6` |
| `w/o env` objective | Chỉ `L_cls` |
| Graph Focal Loss | Không dùng |
| Soft Dice Loss | Không dùng |
| High-pass scaling (`epsilon`) | 1.0 |
| KNN (`k`) / environmental hops | 10 / 2 |
| Beta normalization | `paper` |
| Random Seeds | 5 independent runs: `[0,1,2,3,4]` |
| Edge deletion | Không (`0`) |

### 2.2 Software và phần cứng đã chạy

| Configuration | Value đã chạy |
|---|---|
| Python | 3.9.25 |
| Framework | PyTorch `2.0.1+cu118` + DGL `1.1.2+cu118` |
| PyTorch Geometric (PyG) | Không dùng |
| NumPy / scikit-learn | `1.24.4` / `1.3.2` |
| CUDA | `11.8` |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU — 4,096 MiB VRAM |
| NVIDIA driver | 595.95 |
| CPU | 12th Gen Intel Core i5-12500H — 12 cores / 16 logical processors |
| Memory | 15.71 GiB usable (16 GB installed) |
| Operating System | Windows 11 Home Single Language, build 10.0.26200 |
| Peak GPU allocated | 1,343.88 MiB lớn nhất trong 40 full runs |

Các giá trị bài báo công bố được giữ nguyên: hidden dimension 64, `C=2`, split stratified 40/20/40 và 100 epoch. Không xóa cạnh. Cùng một split và cùng năm seed `[0,1,2,3,4]` được dùng cho cả bốn biến thể.

Các tham số paper không công bố được khóa trước khi xem test: `epsilon=1`, `k=10`, `alpha=5/6`. Learning rate `0.01` và weight decay `0` theo released code. `beta_scale=paper` dùng hệ số theo công thức paper-aligned.
Bài báo không nêu số lần chạy hoặc danh sách random seed cho Table 3; năm seed `[0,1,2,3,4]` là protocol tái lập được khóa trước của thí nghiệm này.

- **Clean**: chọn checkpoint và threshold bằng validation; đây là kết quả chính.
- **Repo-compatible**: chọn checkpoint và threshold trên test như released repository; có test leakage và chỉ dùng đối chiếu con số công bố.
- Amazon dùng toàn bộ 11,944 node vì Table 1 báo toàn bộ dataset và released code thực tế cũng rơi vào all-node split do typo `amanzon`.

Cấu hình full:

```json
{
  "alpha": 0.8333333333333334,
  "beta_scale": "paper",
  "correct_environment": true,
  "correct_hybrid": true,
  "dataset": "amazon",
  "environment_hops": 2,
  "epochs": 100,
  "epsilon": 1.0,
  "hidden_dim": 64,
  "implementation": "paper",
  "knn_algorithm_version": 2,
  "knn_k": 10,
  "learning_rate": 0.01,
  "legacy_lambda": 0.2,
  "order": 2,
  "use_band_pass": true,
  "use_environment": true,
  "use_high_pass": true,
  "weight_decay": 0.0
}
```

## 3. Dữ liệu và split

| Dataset | Nodes | Features | Anomalies | Train / Validation / Test | Split SHA-256 |
|---|---:|---:|---:|---:|---|
| Amazon | 11,944 | 25 | 821 (6.8737%) | 4,777 / 2,389 / 4,778 | `fcdaf9a8368a4abc08f71b5a63553c8d3960c568d4be3a0e5702f7c719e27012` |
| YelpChi | 45,954 | 32 | 6,677 (14.5297%) | 18,381 / 9,191 / 18,382 | `f4bb698c36449cf3014e5d9f27387eb6ab607d8be7e703876cfee3d59109dc68` |

Môi trường: Python `3.9.25`, PyTorch `2.0.1+cu118`, DGL `1.1.2+cu118`, NumPy `1.24.4`, device `cuda:0` — `NVIDIA GeForce RTX 3050 Laptop GPU`.

## 4. Amazon

### 4.1 Clean protocol

| Biến thể | F1-macro mean ± std | AUC mean ± std | ΔF1 so với full | ΔAUC so với full |
|---|---:|---:|---:|---:|
| SEC-GFD | 91.6945 ± 0.2254 | 97.6046 ± 0.4243 | 0.0000 | 0.0000 |
| w/o high-pass | 91.5732 ± 0.1246 | 97.8169 ± 0.2784 | 0.1212 | -0.2122 |
| w/o band-pass | 91.2339 ± 0.2375 | 96.7650 ± 0.3085 | 0.4606 | 0.8397 |
| w/o env | 91.4354 ± 0.4592 | 97.5929 ± 0.2521 | 0.2591 | 0.0118 |

### 4.2 Repo-compatible protocol

| Biến thể | F1-macro mean ± std | AUC mean ± std | ΔF1 so với full | ΔAUC so với full |
|---|---:|---:|---:|---:|
| SEC-GFD | 92.0960 ± 0.2640 | 98.0762 ± 0.2447 | 0.0000 | 0.0000 |
| w/o high-pass | 91.9192 ± 0.1919 | 98.0404 ± 0.3395 | 0.1768 | 0.0358 |
| w/o band-pass | 91.6520 ± 0.2329 | 97.7303 ± 0.2358 | 0.4439 | 0.3459 |
| w/o env | 91.8506 ± 0.3249 | 98.0120 ± 0.2685 | 0.2453 | 0.0642 |

### 4.3 Đối chiếu trực tiếp Table 3

| Biến thể | Paper F1 | Paper AUC | Ours repo-compatible F1 | Ours repo-compatible AUC | Sai lệch F1 | Sai lệch AUC | Trạng thái |
|---|---:|---:|---:|---:|---:|---:|---|
| SEC-GFD | 92.2700 | 98.1900 | 92.0960 | 98.0762 | -0.1740 | -0.1138 | **MATCH** |
| w/o high-pass | 91.4800 | 97.2800 | 91.9192 | 98.0404 | +0.4392 | +0.7604 | **NOT MATCH** |
| w/o band-pass | 90.2900 | 96.3100 | 91.6520 | 97.7303 | +1.3620 | +1.4203 | **NOT MATCH** |
| w/o env | 91.8800 | 97.1400 | 91.8506 | 98.0120 | -0.0294 | +0.8720 | **NOT MATCH** |

Tiêu chí đối chiếu được giữ như baseline trước: `±1.0` điểm F1 và `±0.5` điểm AUC. Chỉ hàng full SEC-GFD đạt đồng thời hai tolerance; ba hàng loại bỏ thành phần không tái lập được giá trị tuyệt đối của Table 3.

### 4.4 Kết quả từng seed

| Biến thể | Seed | Clean F1 | Clean AUC | Repo-compatible F1 | Repo-compatible AUC |
|---|---:|---:|---:|---:|---:|
| SEC-GFD | 0 | 91.4679 | 97.6615 | 92.1873 | 98.3858 |
| SEC-GFD | 1 | 92.0832 | 98.2195 | 92.3913 | 98.3370 |
| SEC-GFD | 2 | 91.6709 | 97.4735 | 92.2847 | 97.9564 |
| SEC-GFD | 3 | 91.4812 | 97.7560 | 91.9693 | 97.7517 |
| SEC-GFD | 4 | 91.7692 | 96.9127 | 91.6472 | 97.9501 |
| w/o high-pass | 0 | 91.6722 | 97.5605 | 91.8424 | 97.9640 |
| w/o high-pass | 1 | 91.4529 | 98.0410 | 92.1439 | 98.1411 |
| w/o high-pass | 2 | 91.5759 | 98.1533 | 91.7948 | 98.5695 |
| w/o high-pass | 3 | 91.7457 | 97.4280 | 92.1439 | 97.5114 |
| w/o high-pass | 4 | 91.4195 | 97.9015 | 91.6709 | 98.0158 |
| w/o band-pass | 0 | 91.4940 | 96.3286 | 91.4094 | 97.5891 |
| w/o band-pass | 1 | 91.0578 | 96.5474 | 91.5509 | 97.8172 |
| w/o band-pass | 2 | 91.1770 | 96.7777 | 91.4376 | 97.8957 |
| w/o band-pass | 3 | 91.5200 | 97.2129 | 91.9433 | 98.0042 |
| w/o band-pass | 4 | 90.9206 | 96.9582 | 91.9189 | 97.3455 |
| w/o env | 0 | 91.7701 | 97.5525 | 91.8910 | 98.1081 |
| w/o env | 1 | 91.7948 | 97.4911 | 92.3755 | 97.9860 |
| w/o env | 2 | 90.5455 | 97.9112 | 91.4716 | 97.6099 |
| w/o env | 3 | 91.5004 | 97.8122 | 91.9693 | 98.4366 |
| w/o env | 4 | 91.5661 | 97.1973 | 91.5458 | 97.9197 |

### 4.5 Diễn giải đóng góp theo clean protocol

- Bỏ **high-pass** làm F1 giảm 0.1212 điểm và AUC tăng 0.2122 điểm so với full.
- Bỏ **band-pass** làm F1 giảm 0.4606 điểm và AUC giảm 0.8397 điểm so với full.
- Bỏ **local environmental constraint** làm F1 giảm 0.2591 điểm và AUC giảm 0.0118 điểm so với full.

### 4.6 Runtime và tính ổn định

| Biến thể | Tổng runtime 5 seed (s) | Peak GPU lớn nhất (MiB) | NaN epochs | Inf epochs |
|---|---:|---:|---:|---:|
| SEC-GFD | 99.89 | 1343.88 | 0 | 0 |
| w/o high-pass | 95.65 | 1060.29 | 0 | 0 |
| w/o band-pass | 49.87 | 1054.36 | 0 | 0 |
| w/o env | 106.00 | 1005.30 | 0 | 0 |

## 5. YelpChi

> Paper không có Table 3 cho YelpChi. Vì vậy phần này đo đóng góp thành phần, không tuyên bố match một ablation target không tồn tại. Full model chỉ được tham khảo với Table 2: 77.73 F1 / 91.39 AUC.

### 5.1 Clean protocol

| Biến thể | F1-macro mean ± std | AUC mean ± std | ΔF1 so với full | ΔAUC so với full |
|---|---:|---:|---:|---:|
| SEC-GFD | 69.7168 ± 0.1374 | 83.2323 ± 0.3711 | 0.0000 | 0.0000 |
| w/o high-pass | 69.8158 ± 0.6882 | 83.0415 ± 0.8157 | -0.0990 | 0.1908 |
| w/o band-pass | 69.1456 ± 0.6361 | 81.6059 ± 0.3806 | 0.5712 | 1.6264 |
| w/o env | 70.9054 ± 0.9901 | 83.7647 ± 0.9631 | -1.1886 | -0.5324 |

### 5.2 Repo-compatible protocol

| Biến thể | F1-macro mean ± std | AUC mean ± std | ΔF1 so với full | ΔAUC so với full |
|---|---:|---:|---:|---:|
| SEC-GFD | 69.9864 ± 0.1972 | 83.2483 ± 0.3894 | 0.0000 | 0.0000 |
| w/o high-pass | 69.9684 ± 0.7669 | 83.0696 ± 0.7793 | 0.0180 | 0.1787 |
| w/o band-pass | 69.5564 ± 0.2958 | 81.6285 ± 0.4071 | 0.4300 | 1.6198 |
| w/o env | 71.0103 ± 0.9295 | 83.8454 ± 0.9382 | -1.0238 | -0.5971 |

### 5.3 Kết quả từng seed

| Biến thể | Seed | Clean F1 | Clean AUC | Repo-compatible F1 | Repo-compatible AUC |
|---|---:|---:|---:|---:|---:|
| SEC-GFD | 0 | 69.6221 | 83.1891 | 69.9326 | 83.1385 |
| SEC-GFD | 1 | 69.8248 | 83.1364 | 70.0612 | 83.0727 |
| SEC-GFD | 2 | 69.6782 | 82.6176 | 69.7346 | 82.6809 |
| SEC-GFD | 3 | 69.9192 | 83.6975 | 70.3208 | 83.7964 |
| SEC-GFD | 4 | 69.5397 | 83.5210 | 69.8828 | 83.5529 |
| w/o high-pass | 0 | 69.3043 | 82.5550 | 69.3043 | 82.5550 |
| w/o high-pass | 1 | 69.0181 | 81.9196 | 69.0674 | 82.0285 |
| w/o high-pass | 2 | 69.7880 | 82.9592 | 70.0014 | 83.0555 |
| w/o high-pass | 3 | 69.9480 | 83.4423 | 70.2277 | 83.3775 |
| w/o high-pass | 4 | 71.0207 | 84.3315 | 71.2411 | 84.3315 |
| w/o band-pass | 0 | 68.4376 | 81.6293 | 69.4694 | 81.7141 |
| w/o band-pass | 1 | 69.3096 | 81.2461 | 69.5616 | 81.4572 |
| w/o band-pass | 2 | 70.1013 | 82.1791 | 70.1013 | 82.1791 |
| w/o band-pass | 3 | 69.4379 | 81.8324 | 69.4379 | 81.8324 |
| w/o band-pass | 4 | 68.4414 | 81.1427 | 69.2117 | 80.9598 |
| w/o env | 0 | 71.5021 | 84.1615 | 71.5962 | 84.3585 |
| w/o env | 1 | 70.8546 | 83.0395 | 70.8035 | 83.2378 |
| w/o env | 2 | 69.4160 | 82.6010 | 69.5710 | 82.6774 |
| w/o env | 3 | 72.3465 | 85.3730 | 72.3465 | 85.3730 |
| w/o env | 4 | 70.4076 | 83.6486 | 70.7341 | 83.5803 |

### 5.4 Diễn giải đóng góp theo clean protocol

- Bỏ **high-pass** làm F1 tăng 0.0990 điểm và AUC giảm 0.1908 điểm so với full.
- Bỏ **band-pass** làm F1 giảm 0.5712 điểm và AUC giảm 1.6264 điểm so với full.
- Bỏ **local environmental constraint** làm F1 tăng 1.1886 điểm và AUC tăng 0.5324 điểm so với full.

Full YelpChi repo-compatible đạt **69.9864 F1 / 83.2483 AUC**, thấp hơn Table 2 lần lượt **-7.7436 / -8.1417** điểm.

### 5.5 Runtime và tính ổn định

| Biến thể | Tổng runtime 5 seed (s) | Peak GPU lớn nhất (MiB) | NaN epochs | Inf epochs |
|---|---:|---:|---:|---:|
| SEC-GFD | 144.48 | 1278.72 | 0 | 0 |
| w/o high-pass | 132.98 | 1206.87 | 0 | 0 |
| w/o band-pass | 73.98 | 1184.34 | 0 | 0 |
| w/o env | 125.60 | 986.40 | 0 | 0 |

## 6. Kết luận

- Amazon full SEC-GFD đạt **92.0960 / 98.0762**, gần hàng full Table 3 **92.27 / 98.19**.
- Trên Amazon, band-pass là thành phần spectral đóng góp rõ nhất, cùng xu hướng định tính của paper; nhưng độ giảm của ba ablation không khớp các giá trị Table 3.
- Trên YelpChi, bỏ band-pass làm giảm rõ cả F1 và AUC, nhưng bỏ local environmental constraint lại cải thiện kết quả với cấu hình đã khóa. Vì vậy environmental constraint hiện tại không giải thích được khoảng cách YelpChi với Table 2.
- Kết luận tổng thể cho tái lập Table 3 Amazon là **NOT MATCH**: hàng full match tolerance, nhưng ba hàng ablation không match đồng thời F1/AUC.

## 7. Giới hạn tái lập

- Paper không công bố `epsilon`, KNN `k`, hệ số cân bằng cụ thể, random seed hay độ lệch chuẩn của Table 3. Các giá trị chưa công bố đã được khóa trước và không tune theo test.
- Released repository không chứa đầy đủ KNN environmental view mô tả trong paper. Local environmental constraint ở đây là implementation paper-aligned theo các phương trình và target masking hai hop đã audit, nhưng không thể chứng minh bitwise giống private implementation tạo Table 3.
- DGL sparse reductions trên GPU có thể không bitwise-deterministic giữa process; kết luận dựa trên phân phối năm seed thay vì một run đẹp nhất.
- YelpChi là ablation mở rộng do paper không báo Table 3 trên dataset này.

## 8. Kiểm tra tính hợp lệ

- Mỗi dataset chạy 4 biến thể × 5 seed × 100 epoch, tổng cộng 40 full runs.
- Các biến thể trong cùng dataset dùng cùng split hash và cùng hyperparameters ngoài thành phần bị loại bỏ.
- `w/o env` không dựng KNN branch và objective chỉ còn classification loss.
- Báo cáo ghi riêng clean và repo-compatible để không che giấu test leakage.
- Raw JSON và predictions nằm trong `repro_results/table3_ablation/` và được git-ignore; có thể tái sinh bằng runner.

## 9. Chạy lại

```powershell
conda activate sec-gfd-repro
python -m unittest discover -s tests -v
python -m experiments.run_table3_ablation --stage all --device cuda:0
```
