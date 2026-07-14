# Báo cáo baseline SEC-GFD trên Amazon

Ngày chạy: 2026-07-13  
Source commit: `97faa51`  
Trạng thái source: không sửa `main.py`, `dataset.py`, `utils.py` hoặc các file trong `model/`

## Kết luận

**Kết quả metric: MATCH.** Trung bình 5 seed đạt **F1-macro 91.9571** và **AUC 97.7474**. So với Table 2 của bài báo (`92.35 / 98.23`), độ lệch lần lượt là `-0.3929` và `-0.4826`, đều nằm trong ngưỡng đã chốt (`±1.0 F1`, `±0.5 AUC`).

**Kết quả clean-run: không đạt hoàn toàn.** Có 5 epoch sinh `loss: nan` trên 3/5 seed, dù quá trình vẫn hoàn thành và metric cuối hữu hạn. Ngoài ra, biểu diễn edge của `FraudAmazonDataset` trong DGL hiện tại không khớp con số edge trong Table 1 của bài báo.

Vì vậy kết luận chính xác là: **Amazon match về metric, nhưng baseline có cảnh báo về numerical stability và dataset edge representation.** Chưa sửa code hoặc chuyển sang Yelp trong lần chạy này.

## Cấu hình chạy

| Thành phần | Giá trị |
|---|---|
| Python | 3.9.25 |
| PyTorch | 2.0.1+cu118 |
| DGL | 1.1.2+cu118 |
| NumPy | 1.24.4 |
| SciPy | 1.10.1 |
| scikit-learn | 1.3.2 |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, `cuda:0` |
| Dataset | `FraudAmazonDataset` của DGL |
| Seeds | `0, 1, 2, 3, 4` |
| Epochs | 100 mỗi seed |
| Train ratio | 0.4 |
| Hidden dimension | 64 |
| Order `C` | 2 |
| `lambda` | 0.2 |
| Edge deletion | 0 |

Runner tạm chỉ override device từ `cuda:1` sang `cuda:0` và gọi `setup_seed()` trước từng trial. Các hành vi đã audit như lỗi `amanzon`, chọn threshold/checkpoint trên test set, environmental loss hiện tại và cấu trúc 5 filter vẫn được giữ nguyên.

## Kiểm tra dataset

Các thống kê khớp bài báo:

| Thuộc tính | DGL đã tải | Table 1 |
|---|---:|---:|
| Nodes | 11,944 | 11,944 |
| Features | 25 | 25 |
| Anomalies | 821 / 6.8737% | 6.87% |

Edge count không khớp trực tiếp:

| Biểu diễn | Số edge |
|---|---:|
| Tổng ba directed relations do DGL tải | 9,557,648 |
| Sau `to_homogeneous` và thêm self-loop như code | 9,569,592 |
| Sau gộp parallel relations bằng `dgl.to_simple` | 8,835,152 |
| Unique unordered non-self pairs | 4,417,576 |
| Table 1 của bài báo | 4,398,392 |

Ba relation DGL gồm `net_upu=351,216`, `net_usu=7,132,958`, `net_uvu=2,073,474`. Không có cách đếm nào ở trên cho đúng `4,398,392`; đây có thể là khác biệt preprocessing hoặc snapshot dataset.

Split thực tế cố định cho cả 5 seed:

```text
train = 4,777
validation = 2,365
test = 4,802
```

## Kết quả 5 seed

| Seed | F1-macro | AUC | Thời gian | Peak GPU allocated |
|---:|---:|---:|---:|---:|
| 0 | 92.0184 | 97.9792 | 18.32 s | 1,367.60 MiB |
| 1 | 91.8987 | 97.3564 | 18.10 s | 1,369.43 MiB |
| 2 | 91.9666 | 97.7697 | 18.26 s | 1,369.43 MiB |
| 3 | 92.2269 | 98.0203 | 18.54 s | 1,369.43 MiB |
| 4 | 91.6751 | 97.6116 | 18.95 s | 1,369.43 MiB |
| **Mean** | **91.9571** | **97.7474** | **18.43 s** | — |
| **Population std** | **0.1787** | **0.2450** | — | — |
| **Min / max** | **91.6751 / 92.2269** | **97.3564 / 98.0203** | — | — |

Tổng thời gian huấn luyện 5 seed là khoảng 92.16 giây, không tính thời gian tạo environment và tải dataset.

### So với tiêu chí MATCH

| Metric | Mean | Target | Sai lệch tuyệt đối | Ngưỡng | Kết quả |
|---|---:|---:|---:|---:|---|
| F1-macro | 91.9571 | 92.35 | 0.3929 | 1.0 | PASS |
| AUC | 97.7474 | 98.23 | 0.4826 | 0.5 | PASS |

Lưu ý AUC chỉ nằm trong tolerance với khoảng dư khoảng `0.0174` điểm.

## Cảnh báo numerical stability

Các epoch có loss NaN:

| Seed | Epochs |
|---:|---|
| 0 | Không có |
| 1 | 4 |
| 2 | 8, 99 |
| 3 | Không có |
| 4 | 10, 75 |

Tổng cộng có 5 NaN epoch trên 500 epoch. Mỗi seed cũng có ít nhất một epoch loss âm. Hiện tượng này phù hợp với audit của `cal_nceloss`: code lấy `-log(nor/abn)` trực tiếp trên trung bình cosine similarity, nên tỷ lệ có thể âm hoặc không hợp lệ. Việc loss trở lại hữu hạn ở epoch sau không làm cảnh báo này biến mất.

Các run vẫn trả metric hữu hạn vì code lựa chọn kết quả tốt nhất trên test set qua nhiều epoch. Log cũng có `UndefinedMetricWarning` ở một số epoch khi model không dự đoán positive sample.

## Artifact

- Kết quả đầy đủ dạng JSON: [`.baseline_tmp/amazon_full/results.json`](.baseline_tmp/amazon_full/results.json)
- Log seed 0: [`.baseline_tmp/amazon_full/seed_0.log`](.baseline_tmp/amazon_full/seed_0.log)
- Log seed 1: [`.baseline_tmp/amazon_full/seed_1.log`](.baseline_tmp/amazon_full/seed_1.log)
- Log seed 2: [`.baseline_tmp/amazon_full/seed_2.log`](.baseline_tmp/amazon_full/seed_2.log)
- Log seed 3: [`.baseline_tmp/amazon_full/seed_3.log`](.baseline_tmp/amazon_full/seed_3.log)
- Log seed 4: [`.baseline_tmp/amazon_full/seed_4.log`](.baseline_tmp/amazon_full/seed_4.log)
- Smoke test: [`.baseline_tmp/amazon_smoke/results.json`](.baseline_tmp/amazon_smoke/results.json)

## Gate tiếp theo

Không commit, không push và không sửa theo audit ở bước baseline này. Nếu tiếp tục, cần giữ kết quả Amazon trên làm regression baseline, sau đó sửa trên một nhánh riêng và đánh giá đồng thời Amazon/Yelp.
