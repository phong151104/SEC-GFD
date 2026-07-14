# Toàn bộ quá trình kiểm tra và tái lập SEC-GFD trên Amazon/YelpChi

## 1. Mục đích của tài liệu

Tài liệu này mô tả toàn bộ công việc đã thực hiện với repository SEC-GFD, từ lúc chưa sửa source code cho tới khi hoàn thành implementation bám sát bài báo và chạy lại thí nghiệm trên Amazon/YelpChi.

Mục tiêu là giúp một người chưa tham gia dự án có thể trả lời được các câu hỏi sau:

1. Code gốc chạy ra kết quả gì trên Amazon và YelpChi?
2. Code gốc khác bài báo ở đâu và vì sao các khác biệt đó đáng kiểm tra?
3. Chúng ta đã sửa gì, mỗi thay đổi nhằm kiểm chứng giả thuyết nào?
4. Cách chọn tham số và đánh giá có tránh test leakage hay không?
5. Kết quả sau sửa có match Table 2 của bài báo không?
6. Người tiếp theo nên hiểu và tiếp tục công việc từ đâu?

Các tài liệu chi tiết liên quan:

- [Phần audit code so với bài báo](#audit-summary)
- [Phần baseline Amazon bằng code gốc](#amazon-baseline)
- [Phần baseline YelpChi bằng code gốc](#yelpchi-baseline)
- [Báo cáo kết quả implementation mới](YELPCHI_PAPER_REPRO_REPORT.md)

## 2. Kết luận ngắn nhất

| Dataset/protocol | Code gốc | Sau khi sửa | Table 2 | Kết luận |
|---|---:|---:|---:|---|
| Amazon, repo-compatible/all-node | 91.9571 / 97.7474 | 92.0123 / 98.0495 | 92.35 / 98.23 | Vẫn match, không regression |
| YelpChi, repo-compatible | 71.4176 / 84.2358 | 71.0976 / 83.9846 | 77.73 / 91.39 | Không match |
| YelpChi, clean validation/test | Chưa có baseline sạch tương đương | 71.0023 / 83.9874 | 77.73 / 91.39 | Không match |

Các số trong bảng có thứ tự `F1-macro / AUC`, đơn vị là điểm phần trăm.

Kết luận quan trọng nhất là:

> Việc sửa implementation theo các công thức đã audit giúp code chạy ổn định, đánh giá sạch hơn và vẫn giữ được Amazon, nhưng không tái tạo được kết quả YelpChi trong bài báo. Khoảng cách YelpChi không thể được giải thích hoặc khắc phục chỉ bằng các lỗi kiến trúc đã tìm thấy trong repository công bố.

## 3. Điểm xuất phát

### 3.1 Source và nhánh làm việc

- Source gốc: commit `97faa51` trên `main`.
- Nhánh triển khai: `fix/yelpchi-paper-repro`.
- Môi trường đo:
  - Python 3.9.25
  - PyTorch 2.0.1+cu118
  - DGL 1.1.2+cu118
  - NumPy 1.24.4
  - scikit-learn 1.3.2
  - NVIDIA GeForce RTX 3050 Laptop GPU 4 GB, `cuda:0`
- Mỗi kết quả cuối dùng 5 seed `[0, 1, 2, 3, 4]`, 100 epoch.

### 3.2 Mục tiêu từ bài báo

Table 2 công bố:

| Dataset | F1-macro | AUC |
|---|---:|---:|
| Amazon | 92.35 | 98.23 |
| YelpChi | 77.73 | 91.39 |

Tiêu chí `MATCH` đã khóa trước khi chạy:

- F1-macro trung bình lệch không quá `±1.0` điểm.
- AUC trung bình lệch không quá `±0.5` điểm.

Những tiêu chí này không được thay đổi sau khi nhìn thấy kết quả.

## 4. Giai đoạn 1 — chạy nguyên trạng code gốc

Mục đích của giai đoạn này là xác định vấn đề có thật sự nằm ở YelpChi hay toàn bộ repository đều không tái lập được. Source code tại `97faa51` không được sửa; chỉ dùng runner ngoài repository để chọn đúng GPU, khóa seed và lưu log.

### 4.1 Vì sao chạy Amazon trước?

Amazon được dùng làm positive control:

- Nếu Amazon cũng lệch lớn, có thể môi trường DGL/PyTorch, dataset hoặc runner đang sai.
- Nếu Amazon match nhưng YelpChi không match, vấn đề có tính dataset-specific và cần tập trung vào graph/preprocessing/local environment của YelpChi.
- Amazon sau đó cũng trở thành regression baseline: sửa YelpChi không nên âm thầm phá kết quả vốn đã match.

<a id="amazon-baseline"></a>

### 4.2 Baseline Amazon bằng code gốc

Runner chỉ thực hiện hai override:

1. Chuyển `cuda:1` hard-code trong repository thành `cuda:0`, vì máy chỉ có một GPU.
2. Gọi `setup_seed()` trước từng trial.

Các hành vi còn lại được giữ nguyên, bao gồm typo `amanzon`, 5 spectral bands, environmental loss cũ và cách chọn checkpoint/threshold trên test.

Kết quả 5 seed:

| Seed | F1-macro | AUC |
|---:|---:|---:|
| 0 | 92.0184 | 97.9792 |
| 1 | 91.8987 | 97.3564 |
| 2 | 91.9666 | 97.7697 |
| 3 | 92.2269 | 98.0203 |
| 4 | 91.6751 | 97.6116 |
| **Mean** | **91.9571** | **97.7474** |

Kết luận: **MATCH**, nhưng chỉ vừa đủ ở AUC; sai lệch AUC so với paper là `-0.4826`, trong khi tolerance là `±0.5`.

Cảnh báo của baseline Amazon:

- Có 5 epoch NaN trên 3/5 seed.
- Mỗi seed từng xuất hiện loss âm.
- Thống kê node/feature/anomaly khớp bài báo, nhưng số unique unordered edge pairs của DGL là `4,417,576`, không khớp `4,398,392` trong Table 1.
- Typo `amanzon` khiến logic loại các node Amazon đầu tiên không bao giờ chạy.

Do đó, Amazon match về metric nhưng chưa phải một run sạch hoặc hoàn toàn tương đương paper.

<a id="yelpchi-baseline"></a>

### 4.3 Baseline YelpChi bằng code gốc

Strict default của repository không chạy được trên YelpChi với DGL 1.1.2:

- `SECGFD` bỏ self-loop trong graph của GCN phụ.
- Sau đó graph có 13 node zero in-degree.
- `GraphConv` của DGL dừng bằng `DGLError` trước epoch đầu tiên.

Để đo metric mà chưa sửa source, runner chỉ bật `allow_zero_in_degree=True` lúc runtime. Phép message passing không đổi; chỉ bỏ DGL safety exception.

Kết quả compatibility run 5 seed:

| Seed | F1-macro | AUC |
|---:|---:|---:|
| 0 | 70.2027 | 82.9026 |
| 1 | 70.8788 | 83.7060 |
| 2 | 71.1392 | 83.7885 |
| 3 | 73.4599 | 86.4695 |
| 4 | 71.4072 | 84.3122 |
| **Mean** | **71.4176** | **84.2358** |

So với paper, YelpChi thấp hơn `6.3124 F1` và `7.1542 AUC`: **NOT MATCH**.

Các kiểm tra đã loại trừ được một số nguyên nhân đơn giản:

- Dataset có đúng `45,954` node, `32` feature và `6,677` anomaly (`14.5297%`).
- Số unique unordered edge pairs là `3,846,979`, khớp chính xác Table 1.
- Không phải do một seed xấu: cả 5 seed đều thấp.
- Không phải do GPU OOM: peak chỉ khoảng 1.25 GiB.
- Có một epoch NaN, xác nhận environmental loss cũ không ổn định.

Kết quả này xác nhận nhận định ban đầu của nhóm: cùng code có thể match Amazon nhưng lệch lớn trên YelpChi.

<a id="audit-summary"></a>

## 5. Giai đoạn 2 — audit code so với bài báo

Audit tĩnh cho thấy repository công bố giống một prototype rút gọn hơn là implementation đầy đủ của thuật toán được mô tả trong bài báo.

### 5.1 Các phần đã gần khớp

- Bài toán binary node classification.
- MLP đầu vào.
- Normalized Laplacian.
- Các Beta band-pass polynomial cơ bản.
- Concatenate output của các bands.
- Weighted cross-entropy để xử lý mất cân bằng lớp.
- Hidden dimension 64 và order `C=2` cho Amazon/YelpChi.

### 5.2 Các mismatch có khả năng ảnh hưởng metric

| Mismatch trong code gốc | Vì sao đáng kiểm tra |
|---|---|
| Code tạo 5 bands khi `C=2`, paper yêu cầu `2C=4` | Nhánh `L²` bị lặp có thể làm classifier học sai tổ hợp phổ |
| High-pass ngầm cố định `epsilon=1` | Paper định nghĩa `epsilon` là hyperparameter trong `[0,1]` |
| Không mask feature target | Feature target có thể đi qua hàng xóm rồi quay lại sau hai hop |
| Dùng GCN + ReLU thay cho SGC tuyến tính | Khác trực tiếp Eq. (11)–(12) và có thể làm biến dạng environmental representation |
| Không có KNN feature view | Thiếu một nửa của local environmental constraint |
| Loss thiếu `exp(cosine)` | Không khớp Eq. (14), có thể tạo ratio âm và NaN |
| Lỗi local/global indexing trong loss | Loss đang lấy nhầm node, đặc biệt nguy hiểm khi split không bắt đầu từ node 0 |
| Environmental branch tách khỏi classifier | Loss phụ gần như không truyền tín hiệu cải thiện logits chính |
| Validation được tạo nhưng không dùng | Epoch và threshold được chọn trên test, gây test leakage |
| Dùng logits trước `optimizer.step()` để đánh giá | Metric mỗi epoch tương ứng model cũ hơn một bước cập nhật |
| `self.conv` là list thường | Các module/parameter tương lai có thể không được đăng ký đúng |
| Hard-code `cuda:1`, typo `amanzon`, path bị bỏ qua | Làm run phụ thuộc máy và protocol Amazon không rõ ràng |

### 5.3 Vì sao không sửa tất cả rồi nhìn test ngay?

Nếu vừa sửa code vừa chọn tham số dựa vào test, ta có thể đạt một con số đẹp nhưng không chứng minh được implementation đúng hoặc có khả năng tổng quát. Vì vậy thí nghiệm được thiết kế theo ba nguyên tắc:

1. Khóa split, seed list, target và tolerance trước khi chạy.
2. Chọn kiến trúc/hyperparameter chỉ bằng validation.
3. Chỉ unblind test sau khi cấu hình cuối được khóa.

## 6. Giai đoạn 3 — implementation mới và lý do của từng thay đổi

### 6.1 Data và graph representation

Thay đổi:

- Tạo split stratified chính xác 40/20/40 bằng `split_seed=2`.
- YelpChi có `18,381 train / 9,191 validation / 18,382 test`.
- Lưu split indices và SHA-256 để mọi config dùng đúng cùng node.
- Không dùng DGL built-in masks vì chúng là 70/10/20, không khớp paper.
- Gộp parallel edges thành weighted-simple edges nhưng giữ tổng multiplicity.
- Spectral graph có đúng một self-loop/node.
- Environmental graph bỏ self-loop và xử lý isolated node thành zero-neighborhood.

Lý do:

- Cố định nguồn biến thiên do split.
- Weighted-simple graph cho phép tính normalization và `diag(S²)` rõ ràng mà vẫn tương đương message sum của multigraph.
- Tránh dense adjacency `N×N`, vốn không phù hợp YelpChi và càng không mở rộng được lên T-Social.

### 6.2 Hybrid-pass filters

Thay đổi:

- Chuyển filter container sang `nn.ModuleList`.
- Với order `C`, tạo đúng `C+1` Beta bands và `C-1` pure high-pass bands.
- `C=2` tạo đúng 4 bands thay vì 5.
- High-pass dùng `R_j = (epsilon I - A_tilde)^j`.
- Cho phép `epsilon ∈ [0,1]`.
- Giữ hai beta normalization `paper` và `legacy` làm controlled ambiguity vì audit phát hiện một hệ số chung khác nhau giữa công thức và code.

Lý do:

- Kiểm tra trực tiếp giả thuyết rằng band dư và high-pass không đúng công thức là nguyên nhân làm YelpChi lệch.
- `beta_scale` chỉ thay một hệ số chung, không thay hình dạng frequency band; linear layer sau đó có thể hấp thụ scale, nhưng scale vẫn có thể ảnh hưởng optimization.

### 6.3 Local environmental constraint

Thay đổi:

- KNN được tìm từ cosine similarity của raw features, loại chính target node.
- Tính theo block, không materialize full cosine matrix `45,954 × 45,954`.
- KNN view và graph-neighborhood view dùng shared encoder representation `H0`, để environmental loss có gradient vào classifier.
- Khóa environment ở hai hop:

```text
H1 = S × H0
H2 = S × H1 - diag(S²) × H0
H_neigh = mean(H1, H2)
H_knn = mean(H0 của k nearest neighbors)
```

- Thành phần `diag(S²) × H0` loại chính xác phần feature target đi qua hàng xóm rồi quay lại target ở hop 2.
- Loss mới:

```text
L_env = -(logmeanexp(sim_normal) - logmeanexp(sim_anomaly))
sim = cosine(H_neigh, H_knn)
```

- Objective:

```text
L = alpha × L_classification + (1-alpha) × L_env
```

Lý do:

- Bám Eq. (11)–(15) của paper.
- `logmeanexp` tương đương log của mean exponential nhưng ổn định số học.
- Global train indices sửa lỗi dùng nhầm node.
- Shared `H0` bảo đảm environmental constraint thực sự ảnh hưởng phần representation dùng để phân loại.

### 6.4 Protocol đánh giá

Implementation lưu hai protocol riêng:

1. `clean`:
   - Chọn epoch bằng validation F1 + AUC.
   - Chọn F1 threshold trên validation.
   - Test đúng một lần sau khi checkpoint/threshold đã khóa.
2. `repo_compat`:
   - Sau khi config cuối đã khóa bằng validation, replay cách repository chọn epoch và threshold trực tiếp trên test.
   - Chỉ dùng để so sánh với Table 2/code công bố.
   - Phải được ghi rõ có test leakage.

Lý do:

- `clean` là kết quả có ý nghĩa khoa học hơn.
- `repo_compat` giúp kiểm tra liệu khoảng cách với paper có đơn thuần do protocol leakage của code gốc hay không.

### 6.5 Reproducibility và test

Đã bổ sung:

- `environment.yml` khóa dependency.
- CLI cho device, seed, split seed, epsilon, k, alpha, beta scale, data path và output path.
- JSON cho từng run: config, split hash, validation history, runtime, peak GPU và NaN/Inf epochs.
- 8 unit tests cho band count, high-pass, beta scale, split, KNN, target masking, environmental gradient và isolated nodes.
- Runner có resume theo config hash.

## 7. Giai đoạn 4 — thiết kế và lý do của chuỗi thí nghiệm

### 7.1 Baseline lock

Trước khi sửa kiến trúc, legacy runner mới được so với baseline seed 0.

- Runner mới: `70.0603 F1 / 83.0762 AUC`.
- Baseline cũ: `70.2027 / 82.9026`.

Độ lệch nhỏ xác nhận runner không tự tạo ra khoảng cách lớn. Phần còn lại chủ yếu do fresh evaluation sau optimizer step và DGL GPU reduction.

### 7.2 Ablation

Mục đích của ablation là trả lời: hybrid fix và environmental fix đóng góp riêng lẻ ra sao, thay vì chỉ nhìn full model.

Kết quả validation seed 0, KNN v2:

| Variant | Validation F1 | Validation AUC | Ý nghĩa |
|---|---:|---:|---|
| Legacy | 70.3642 | 82.9233 | Mốc so sánh cùng runner/split |
| Correct hybrid only | 71.6383 | 83.5386 | Hybrid fix có cải thiện ở run này |
| Correct environment only | 68.7936 | 81.7808 | Environmental fix riêng lẻ không đủ và có thể xung đột với legacy hybrid |
| Full paper implementation | 71.1811 | 83.1639 | Full model vẫn xa paper |

Không nên diễn giải quá mức một seed vì DGL GPU sparse reduction không bitwise-deterministic giữa các process. Ablation chủ yếu dùng để phát hiện lỗi lớn và định hướng screening.

### 7.3 Vì sao sweep `epsilon`, `k` và `alpha`?

Bài báo mô tả vai trò nhưng không công bố rõ giá trị cụ thể dùng cho YelpChi:

- `epsilon` quyết định high-pass operator.
- `k` quyết định kích thước KNN environment.
- `alpha` cân bằng classification loss và environmental loss.

Grid validation-only:

- `epsilon ∈ {0.0, 0.5, 1.0}`
- `k ∈ {5, 10, 20}`
- `alpha ∈ {0.8, 5/6, 0.9}`

Tổng cộng 27 core configs trên seed 0. Sau đó chạy thêm 7 config mới từ tổ hợp:

- `beta_scale ∈ {paper, legacy}`
- `learning_rate ∈ {0.005, 0.01}`
- `weight_decay ∈ {0, 5e-4}`

Các lựa chọn này được giới hạn trước để kiểm tra ambiguity/optimization hợp lý, không mở rộng vô hạn cho tới khi test gần paper.

### 7.4 Vì sao xác nhận top 3 bằng 5 seed?

Một config đứng đầu seed 0 có thể chỉ may mắn do initialization hoặc GPU reduction. Vì vậy:

1. Xếp hạng 34 config bằng validation seed 0.
2. Chọn top 3.
3. Chạy mỗi config với 5 seed.
4. Chọn final config bằng mean validation score qua 5 seed.
5. Sau đó mới unblind test.

Final config được chọn:

```text
implementation = paper
epsilon = 1.0
k = 10
alpha = 0.9
beta_scale = legacy
learning_rate = 0.005
weight_decay = 0.0005
hidden_dim = 64
C = 2
epochs = 100
knn_algorithm_version = 2
```

### 7.5 Sự cố KNN v1 và vì sao phải chạy lại

Trong review harness, tie-break KNN v1 được phát hiện dùng `float32 epsilon × node_id`. Với 45,954 node, perturbation tối đa có thể khoảng `0.0055`, đủ lớn để thay nearest neighbors thật thay vì chỉ phá hòa.

Đo overlap giữa KNN v1 và cosine thuần:

| k | Mean neighbor-set overlap | Tỷ lệ node giữ nguyên toàn bộ set |
|---:|---:|---:|
| 5 | 88.50% | 50.11% |
| 10 | 89.81% | 27.76% |
| 20 | 90.97% | 10.66% |

Do ảnh hưởng đáng kể, toàn bộ kết quả v1 bị loại khỏi kết luận. KNN v2 không perturb cosine, config/cache được version hóa, và toàn bộ ablation, 34-config screening, top-3 confirmation cùng Amazon regression được chạy lại.

Đây là lý do tài liệu và báo cáo cuối chỉ chấp nhận `knn_algorithm_version=2`.

## 8. Kết quả cuối trên YelpChi

### 8.1 Clean protocol

| Seed | F1-macro | AUC |
|---:|---:|---:|
| 0 | 71.4723 | 84.3419 |
| 1 | 70.1275 | 83.4387 |
| 2 | 71.3683 | 84.1081 |
| 3 | 71.7180 | 84.2129 |
| 4 | 70.3256 | 83.8354 |
| **Mean** | **71.0023** | **83.9874** |
| **Population std** | **0.6466** | **0.3210** |

### 8.2 Repo-compatible protocol

| Seed | F1-macro | AUC |
|---:|---:|---:|
| 0 | 71.5488 | 84.3144 |
| 1 | 70.4137 | 83.4282 |
| 2 | 71.3683 | 84.1081 |
| 3 | 71.7331 | 84.2370 |
| 4 | 70.4239 | 83.8354 |
| **Mean** | **71.0976** | **83.9846** |
| **Population std** | **0.5661** | **0.3224** |

So với Table 2:

- F1 thấp hơn `6.6324` điểm.
- AUC thấp hơn `7.4054` điểm.
- Kết luận: **NOT MATCH**.

Toàn bộ 5 seed finite, không có NaN/Inf. Tổng thời gian cấu hình cuối khoảng 140.38 giây; peak GPU allocated khoảng 1,283.17 MiB.

### 8.3 So với code gốc

| YelpChi | F1-macro | AUC |
|---|---:|---:|
| Code gốc compatibility run | 71.4176 | 84.2358 |
| Implementation mới, repo-compatible | 71.0976 | 83.9846 |
| Chênh lệch mới − gốc | -0.3200 | -0.2512 |

Implementation mới không cải thiện metric YelpChi so với code gốc, dù đã sửa numerical stability, indexing, architecture và evaluation flow.

Điều này là một kết quả âm nhưng quan trọng: các lỗi đã audit là lỗi thật về tính trung thành/reproducibility, nhưng không phải nguyên nhân đủ để giải thích con số Table 2 trên YelpChi.

## 9. Kết quả cuối trên Amazon

Amazon được chạy với nguyên final config chọn từ YelpChi, không retune.

### 9.1 Intended eligible nodes `3305...N-1`

| Protocol | Mean F1-macro | Mean AUC |
|---|---:|---:|
| Clean | 92.1500 | 97.7375 |
| Repo-compatible | 92.9055 | 97.7516 |

Protocol này sửa ý định bị typo `amanzon` trong source gốc.

### 9.2 Legacy all-node split

| Protocol | Mean F1-macro | Mean AUC |
|---|---:|---:|
| Clean | 91.7610 | 97.8511 |
| Repo-compatible | 92.0123 | 98.0495 |

So sánh cùng legacy all-node/repo-compatible:

| Amazon | F1-macro | AUC |
|---|---:|---:|
| Code gốc | 91.9571 | 97.7474 |
| Implementation mới | 92.0123 | 98.0495 |
| Chênh lệch mới − gốc | +0.0552 | +0.3021 |

Kết luận: **NO REGRESSION**. Amazon vẫn nằm trong tolerance so với Table 2, và không run nào có NaN/Inf.

## 10. Chúng ta học được gì từ hai dataset?

### 10.1 Vì sao Amazon vẫn match?

Các khả năng phù hợp với bằng chứng hiện tại:

- Amazon vốn đã gần target và ít nhạy hơn với các ambiguity của local environment.
- Test-selection của repo-compatible tạo lợi thế nhất định.
- Một số thay đổi, như stable loss và correct filtering, không làm suy giảm representation trên Amazon.
- All-node protocol gốc có thể mang lại phân bố dễ hơn intended eligible-node protocol ở một số seed, dù kết quả trung bình hiện tại đều cao.

### 10.2 Vì sao YelpChi vẫn lệch?

Không có đủ bằng chứng để kết luận một nguyên nhân duy nhất. Các khả năng còn lại gồm:

1. Code thực sự dùng để tạo Table 2 không trùng repository công bố.
2. Bài báo không công bố đầy đủ `k`, `epsilon`, `alpha`, optimizer hoặc preprocessing chi tiết.
3. Local environmental module trong paper còn ambiguity về representation/aggregation mà source không giải đáp.
4. Dataset snapshot hoặc cách collapse multi-relations có thể khác, dù YelpChi statistics hiện khớp Table 1.
5. DGL/PyTorch version và sparse GPU reduction có thể ảnh hưởng, nhưng khó giải thích toàn bộ khoảng cách hơn 7 AUC.
6. Một preprocessing hoặc sampling step chưa được công bố có thể tồn tại.

Đáng chú ý, repo-compatible cũng chỉ đạt khoảng 83.98 AUC. Vì vậy việc loại test leakage không phải nguyên nhân làm kết quả mới thấp; ngay cả khi replay leakage, khoảng cách vẫn còn gần như nguyên vẹn.

### 10.3 Vì sao dừng thay vì tiếp tục tune?

Search space đã được khóa trước và chọn hoàn toàn bằng validation. Sau khi final config không match, kế hoạch yêu cầu dừng để tránh:

- Tune trực tiếp vào test.
- Chọn seed đẹp.
- Đổi split cho tới khi gần paper.
- Tăng search space không giới hạn mà vẫn gọi kết quả là reproduction.

Do đó `NOT MATCH` là kết luận trung thực của protocol đã định, không phải lỗi chạy chưa xong.

## 11. Giới hạn cần biết khi đọc kết quả

- DGL sparse reduction trên GPU không bitwise-deterministic giữa các process dù seed được khóa. Vì vậy kết luận dựa trên 5 seed, không dựa vào một run.
- Amazon DGL hiện có số edge pairs khác Table 1; YelpChi thì khớp.
- Repo-compatible có test leakage và chỉ dùng để so với code/paper, không phải metric triển khai đáng tin cậy.
- KNN v1 là artifact thăm dò đã bị loại; chỉ KNN v2 là kết quả chính thức.
- Báo cáo chứng minh implementation đã thử không match, không chứng minh rằng kết quả paper sai.

## 12. Code và artifact hiện tại

Các thay đổi nằm trên branch `fix/yelpchi-paper-repro`:

| Commit | Nội dung |
|---|---|
| `c2f3c38` | Paper-aligned model, data/split protocol và experiment runner |
| `bc6f101` | Environment lock, README và unit tests |
| `06ba244` | Báo cáo kết quả YelpChi/Amazon |
| `0c7cc05` | Tài liệu tổng hợp toàn bộ workflow tái lập và diễn giải kết quả |

Các file chính:

- `main.py`: CLI, training loop, clean/repo-compatible evaluation.
- `dataset.py`: graph preparation, exact split và split hashing.
- `model/SECGFD.py`: hybrid filters và local environmental constraint.
- `utils.py`: KNN, stable loss, metrics và seed/device helpers.
- `experiments/run_yelpchi_repro.py`: smoke, ablation, screening, confirmation, Amazon và report stages.
- `tests/test_reproduction.py`: 8 kiểm tra bắt buộc.
- `environment.yml`: môi trường tái lập.
- `repro_results/yelpchi_paper/`: JSON/prediction artifacts được sinh cục bộ và được git-ignore; chúng không có sẵn trên GitHub sau khi clone.

Các báo cáo audit/baseline thăm dò ban đầu không nằm trong branch đã push. Những số liệu và kết luận cần thiết từ chúng đã được tổng hợp trực tiếp trong tài liệu này để người đọc GitHub không phụ thuộc vào file cục bộ.

## 13. Cách chạy lại

```powershell
conda env create -f environment.yml
conda activate sec-gfd-repro

python -m unittest discover -s tests -v

python -m experiments.run_yelpchi_repro `
  --stage all `
  --device cuda:0
```

Nếu muốn dùng một DGL cache riêng trên Windows:

```powershell
$DGL_DATA_PATH = "C:\path\to\dgl-cache"
python -m experiments.run_yelpchi_repro --stage all --device cuda:0 --data-path $DGL_DATA_PATH
```

Có thể chạy từng stage và resume:

```powershell
python -m experiments.run_yelpchi_repro --stage smoke   --device cuda:0
python -m experiments.run_yelpchi_repro --stage ablation --device cuda:0
python -m experiments.run_yelpchi_repro --stage screen  --device cuda:0
python -m experiments.run_yelpchi_repro --stage confirm --device cuda:0
python -m experiments.run_yelpchi_repro --stage amazon  --device cuda:0
python -m experiments.run_yelpchi_repro --stage report
```

## 14. Hướng tiếp theo hợp lý

Nếu tiếp tục điều tra YelpChi, bước tiếp theo không nên là mở grid test-driven. Các hướng có giá trị hơn:

1. Liên hệ tác giả để xin exact training config/code dùng tạo Table 2, đặc biệt `k`, `epsilon`, `alpha`, preprocessing và split indices.
2. Kiểm tra một snapshot DGL/PyTorch gần thời điểm bài báo và chạy cùng split hash.
3. Xin source LaTeX hoặc code nội bộ để xác nhận chính xác Eq. (11)–(14), cách aggregate hops và chỗ local loss chia sẻ parameter.
4. Chạy controlled ablation trên CPU cho một số config để định lượng ảnh hưởng nondeterministic GPU reduction.
5. Chỉ mở một hypothesis mới khi nó có căn cứ từ paper/source, và vẫn chọn bằng validation trước khi unblind test.

Cho tới khi có thêm thông tin bên ngoài, trạng thái kỹ thuật chính xác là:

> Amazon được tái lập và giữ ổn định; YelpChi không tái lập được Table 2 bằng code gốc hoặc implementation paper-aligned đã thử. Khoảng cách còn lại cần thêm thông tin về code/config/preprocessing thực sự dùng trong bài báo.
