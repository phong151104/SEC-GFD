# Báo cáo baseline SEC-GFD trên YelpChi

Ngày chạy: 2026-07-13  
Source commit: `97faa51`  
Trạng thái source: không sửa `main.py`, `dataset.py`, `utils.py` hoặc các file trong `model/`

## Kết luận

**Strict default của repository không chạy được trên YelpChi với DGL 1.1.2.** Sau khi `SECGFD` xóa self-loop khỏi graph dùng cho GCN phụ, graph còn 13 node có in-degree bằng 0. `GraphConv` dừng bằng `DGLError` trước epoch đầu tiên.

Để lấy metric mà không sửa source, runner tạm chỉ bật `GraphConv(allow_zero_in_degree=True)` lúc runtime. Đây là compatibility run: phép message passing không đổi, nhưng DGL không còn chặn 13 zero-degree nodes.

**Kết quả compatibility run: NOT MATCH.** Trung bình 5 seed đạt **F1-macro 71.4176** và **AUC 84.2358**, thấp hơn Table 2 (`77.73 / 91.39`) lần lượt **6.3124** và **7.1542** điểm.

Kết quả xác nhận nhận xét ban đầu: cùng code này có thể match Amazon về metric nhưng lệch lớn trên YelpChi.

## Cấu hình chạy

| Thành phần | Giá trị |
|---|---|
| Python | 3.9.25 |
| PyTorch | 2.0.1+cu118 |
| DGL | 1.1.2+cu118 |
| NumPy | 1.24.4 |
| scikit-learn | 1.3.2 |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, `cuda:0` |
| Dataset | `FraudYelpDataset` của DGL |
| Seeds | `0, 1, 2, 3, 4` |
| Epochs | 100 mỗi seed |
| Train ratio | 0.4 |
| Hidden dimension | 64 |
| Order `C` | 2 |
| `lambda` | 0.2 |
| Edge deletion | 0 |

Runtime-only overrides:

1. `device=cuda:0`, vì máy chỉ có một GPU trong khi repo hard-code `cuda:1`.
2. Gọi `setup_seed()` trước từng trial.
3. `GraphConv(allow_zero_in_degree=True)` để vượt DGL safety check.

Mọi hành vi còn lại vẫn nguyên trạng, gồm 5 spectral filters, environmental loss hiện tại, cách chia dữ liệu và chọn threshold/checkpoint trực tiếp trên test set.

## Dataset và lỗi strict default

| Thuộc tính | DGL đã tải | Table 1 |
|---|---:|---:|
| Nodes | 45,954 | 45,954 |
| Features | 32 | 32 |
| Anomalies | 6,677 / 14.5297% | 14.53% |
| Unique unordered edge pairs | 3,846,979 | 3,846,979 |

Dataset khớp Table 1 khi gộp parallel relations và coi graph là vô hướng:

```text
Directed multi-relation edges trước self-loop: 8,051,348
Effective edges sau to_homogeneous + self-loop: 8,097,302
Directed edges sau dgl.to_simple: 7,693,958
Unique unordered pairs: 3,846,979
```

Sau khi code gọi `dgl.remove_self_loop()` cho GCN phụ, có 13 zero-in-degree và 13 zero-out-degree nodes. Đây là nguyên nhân trực tiếp làm strict default thất bại, không phải do thiếu GPU memory.

Split cố định cho cả 5 seed:

```text
train = 18,381
validation = 9,099
test = 18,474
```

## Kết quả 5 seed

| Seed | F1-macro | AUC | Thời gian | Peak GPU allocated |
|---:|---:|---:|---:|---:|
| 0 | 70.2027 | 82.9026 | 29.74 s | 1,248.36 MiB |
| 1 | 70.8788 | 83.7060 | 35.10 s | 1,248.65 MiB |
| 2 | 71.1392 | 83.7885 | 31.65 s | 1,248.65 MiB |
| 3 | 73.4599 | 86.4695 | 33.54 s | 1,248.65 MiB |
| 4 | 71.4072 | 84.3122 | 33.23 s | 1,248.65 MiB |
| **Mean** | **71.4176** | **84.2358** | **32.65 s** | — |
| **Population std** | **1.0968** | **1.2044** | — | — |
| **Min / max** | **70.2027 / 73.4599** | **82.9026 / 86.4695** | — | — |

Tổng thời gian huấn luyện 5 seed là khoảng 163.27 giây.

### So với Table 2

| Metric | Mean | Paper | Sai lệch | Ngưỡng baseline | Kết quả |
|---|---:|---:|---:|---:|---|
| F1-macro | 71.4176 | 77.73 | -6.3124 | ±1.0 | FAIL |
| AUC | 84.2358 | 91.39 | -7.1542 | ±0.5 | FAIL |

Ngay cả seed tốt nhất (`73.4599 / 86.4695`) vẫn thấp hơn paper đáng kể.

## Cảnh báo numerical stability

Seed 0 xuất hiện `loss: nan` tại epoch 30. Bốn seed còn lại không có NaN hoặc loss âm. Điều này tiếp tục xác nhận `cal_nceloss` hiện tại có thể không ổn định, dù mức độ ít hơn lần chạy Amazon.

Các log cũng có `UndefinedMetricWarning` ở những epoch model không dự đoán positive sample.

## Nhận định ban đầu về độ lệch

Các dữ kiện đã loại trừ được:

- Không phải do sai số node, feature, anomaly ratio hoặc số cặp edge của dataset; các thống kê này khớp Table 1.
- Không phải do một seed xấu; cả 5 seed đều thấp hơn paper.
- Không phải do GPU OOM; peak allocated chỉ khoảng 1.25 GiB.

Các ứng viên cần kiểm tra ở bước sửa tiếp theo:

1. Nhánh local environmental constraint trong code không hiện thực masking + SGC multi-hop + KNN view như bài báo.
2. `cal_nceloss` dùng sai node index và thiếu exponential cosine.
3. Số high-pass bands của code không khớp công thức `2C`.
4. Zero-degree handling không được định nghĩa trong repository, khiến kết quả phụ thuộc phiên bản DGL hoặc bản sửa cục bộ.

Không nên quy toàn bộ khoảng cách metric cho riêng 13 zero-degree nodes; compatibility override chỉ đủ để code chạy, chưa chứng minh đây là nguyên nhân chính của độ lệch.

## Artifact

- Kết quả JSON: [`.baseline_tmp/yelp_full_allowzero/results.json`](.baseline_tmp/yelp_full_allowzero/results.json)
- Log seed 0: [`.baseline_tmp/yelp_full_allowzero/seed_0.log`](.baseline_tmp/yelp_full_allowzero/seed_0.log)
- Log seed 1: [`.baseline_tmp/yelp_full_allowzero/seed_1.log`](.baseline_tmp/yelp_full_allowzero/seed_1.log)
- Log seed 2: [`.baseline_tmp/yelp_full_allowzero/seed_2.log`](.baseline_tmp/yelp_full_allowzero/seed_2.log)
- Log seed 3: [`.baseline_tmp/yelp_full_allowzero/seed_3.log`](.baseline_tmp/yelp_full_allowzero/seed_3.log)
- Log seed 4: [`.baseline_tmp/yelp_full_allowzero/seed_4.log`](.baseline_tmp/yelp_full_allowzero/seed_4.log)
- Strict-default failure: [`.baseline_tmp/yelp_smoke/partial_results.json`](.baseline_tmp/yelp_smoke/partial_results.json)
- Compatibility smoke test: [`.baseline_tmp/yelp_smoke_allowzero/results.json`](.baseline_tmp/yelp_smoke_allowzero/results.json)

## Gate tiếp theo

Chưa sửa code, commit hoặc push. Kết quả này là baseline để so sánh nếu triển khai các sửa đổi từ audit trên một nhánh riêng.
