# Tài liệu giải thích các độ đo và chỉ số báo cáo

Tài liệu này mô tả chính xác ý nghĩa, công thức tính, phạm vi đo và cách đọc toàn bộ các độ đo được xuất ra trong `runs.csv`, `variants.csv`, `paired_metrics.csv`, `paired_categories.csv`, `component_transitions.csv` và `decision.json`. Nguồn tính toán nằm ở [study/metrics.py](../study/metrics.py), [study/runner.py](../study/runner.py) và [study/report.py](../study/report.py).

---

## 1. Quy ước hiệu chuẩn ngưỡng và phân tầng kích thước

* **Hiệu chuẩn ngưỡng (`threshold`, hàm `calibrate`):**
  * Mỗi mô hình/cấu hình lấy một ngưỡng vô hướng riêng từ các pixel ảnh chuẩn của tập `calibration` (`score > threshold`), nhắm tỷ lệ dương tính giả mục tiêu `TARGET_FPR = 1%` (`0,01`).
  * Hàm `calibration` tìm thống kê thứ tự chính xác của toàn bộ pixel float32 bằng hai lượt histogram theo bit. `calibration_fpr` là tỷ lệ vượt ngưỡng thực đạt. Khi có điểm trùng ngưỡng, tỷ lệ này có thể thấp hơn 1%.
* **Tách vùng lỗi ở độ phân giải gốc (`native_mask`):**
  * Từ mask nhị phân ở độ phân giải ảnh gốc (trước mọi phép resize của mô hình), tách các thành phần liên thông 8 hướng (`3×3` structure).
  * Phân tầng theo tỷ lệ diện tích thành phần trên diện tích ảnh gốc `area / (H × W)`:
    * `small`: `<= 0,1%` (`0.001`) diện tích ảnh gốc.
    * `medium`: `> 0,1%` đến `1%` (`0.01`).
    * `large`: `> 1%`.

---

## 2. Nhóm độ đo định vị vùng lỗi và cấp ảnh

| Tên cột / khóa | Phạm vi & cách tính | Ý nghĩa và lưu ý diễn giải |
| --- | --- | --- |
| **`small_pro`** *(Chỉ số chính)* | Trung bình đều qua các thành phần `small` của tỷ lệ pixel trong vùng vượt `threshold` (`score > threshold`). | Đo khả năng **giữ độ phủ trên các vùng lỗi rất nhỏ** tại điểm vận hành thực tế (nhắm 1% FPR). Chỉ số càng cao càng tốt (miền `[0, 1]`). |
| `medium_pro`, `large_pro`, `pro` | Trung bình recall theo vùng ở tầng `medium`, `large`, và toàn bộ vùng lỗi (`pro`). | Cho biết chất lượng định vị theo từng cỡ lỗi tại cùng ngưỡng 1% FPR hiệu chuẩn. |
| **`small_aupro`** *(Đối chứng không ngưỡng)* | Diện tích dưới đường PRO (chỉ tính các vùng `small`) trong dải FPR nền `0% → 5%` (`AUPRO_CUTOFF = 0.05`), chuẩn hóa chia cho `0,05`. Mẫu số FPR dùng toàn bộ pixel không lỗi (gồm nền của cả ảnh lỗi). | **Không phụ thuộc vào một ngưỡng đơn lẻ**, giúp loại trừ trường hợp `small_pro` tăng giả tạo chỉ vì ngưỡng hiệu chuẩn bị trượt sang FPR cao hơn. Bắt buộc đạt biên `>= -3 pp` trong `decision.json`. |
| `medium_aupro`, `large_aupro`, `aupro` | Tương tự `small_aupro` cho tầng `medium`, `large` và toàn bộ thành phần. | Đánh giá đường định vị tổng thể ở vùng FPR thấp (`<= 5%`). |
| `aupro_hist_lower`, `aupro_hist_upper` | Cận dưới và cận trên của `aupro` do rời rạc hóa `2^20` bin float32 (11 bit định trị) (tương ứng `small_aupro_hist_lower/upper`, v.v.). | Dùng để kiểm tra xem có bị trùng bin/rời rạc hóa điểm làm sai lệch tích phân AUPRO hay không; hai cận sát nhau chứng tỏ histogram đủ mịn. |
| `pixel_auroc`, `pixel_ap` | Diện tích dưới đường ROC và Average Precision trên toàn bộ pixel test (dùng 2^20 bin float32 có thứ tự). | `pixel_auroc` thường dễ bão hòa khi lỗi chiếm diện tích nhỏ; `pixel_ap` nhạy hơn với báo động giả ở nền trên toàn ảnh. |
| `image_auroc`, `image_ap` | ROC-AUC và AP cấp ảnh, điểm ảnh lấy `max` của score map đã nội suy về kích thước gốc (tính chính xác, không qua histogram). | Đánh giá khả năng phân loại ảnh bình thường và ảnh có lỗi; lưu ý `max` dễ bị kéo bởi 1 patch nhiễu đơn lẻ. |
| **`normal_fpr`** | Tỷ lệ pixel bị báo dương (`score > threshold`) trên các **ảnh test chuẩn** (không tính nền của ảnh lỗi). | Kiểm tra xem ngưỡng học từ `calibration` có giữ được báo động giả thấp trên tập test chưa thấy hay không (trần cho phép tối đa `2%`). |
| `*_pro_at_full_threshold`, `normal_fpr_at_full_threshold` | Chấm lại các cấu hình không dùng PCA (cùng thang khoảng cách 384D) bằng chính ngưỡng của `full FP32` cùng backbone. | Cô lập tác động của **dịch chuyển thang điểm** (threshold shift) so với sai lệch thứ hạng cục bộ. |

---

## 3. Nhóm độ đo ghép cặp, chuyển dịch vùng và quyết định (`decision.json`)

* **Tổng hợp theo cặp (`paired_metrics.csv`, `paired_categories.csv`):**
  * Với từng `(category, seed)`, tính `delta = candidate - reference`. Trung bình qua các seed trong cùng nhóm sản phẩm, rồi lấy trung bình đều (macro) giữa các nhóm.
  * `ci95_low`, `ci95_high`: khoảng tin cậy 95% hai phía **mô tả** từ **50.000 mẫu bootstrap** ở cấp nhóm sản phẩm (`N >= 2`).
  * `small_pro_lower_bound`, `small_aupro_lower_bound`: cận dưới **Student-t một phía** ở `α = 0,05`: `mean − t(0,95; n−1) · sd / √n` trên delta theo nhóm (cần ít nhất 5 nhóm). Các trần được kiểm theo thứ tự cố định từ lớn đến nhỏ và dừng ở trần đầu tiên không đạt (`testing_procedure = fixed_sequence_largest_budget_first`). Đối với small-AUPRO, cận dùng delta bảo thủ giữa cận dưới histogram của ứng viên và cận trên histogram của full. Khi chỉ điểm ước lượng qua gate, trạng thái là `aupro_resolution_limited`.
* **Điều kiện đạt trần (`status == "qualifies"` trong `decision.json`):**
  Một cấu hình đã khóa đạt chuẩn duy trì chất lượng tại một trần byte khi thỏa **đồng thời**:
  1. `bank_bytes_within_budget`: mọi lượt đều có `artifact_bytes <= budget`.
  2. Có ít nhất `5` nhóm sản phẩm có dữ liệu ghép cặp (`MIN_GROUPS = 5`).
  3. Mức nền `full FP32` đạt tối thiểu `20%` `small_pro` (`MIN_BASELINE = 0.20`).
  4. Cận dưới Student-t một phía của delta `small_pro` và `small_aupro` đều `>= -3` điểm phần trăm (`-0.03`) so với **cả `cnn__full__fp32` lẫn `full FP32` cùng backbone** (khi dùng `vit` hoặc `fusion`).
  5. `normal_fpr` macro trên ảnh test chuẩn `<= 2%` và tăng không quá `+1` điểm phần trăm so với `full FP32`.
* **Trạng thái khác của từng trần:** `insufficient_data` (thiếu nhóm ghép cặp, gồm KSDD2), `baseline_below_floor` (full dưới 20% small-PRO), `aupro_resolution_limited`, `does_not_qualify`, `not_tested_after_stop` (sau trần đầu tiên không đạt trong chuỗi cố định; xem `unadjusted_status`) và `no_locked_candidate`.
* **Khả thi trên dev (`power.json`):** với mỗi biến thể có trần, so với CNN full và full cùng backbone: số nhóm, delta trung bình, độ lệch chuẩn delta theo nhóm, và `required_mean_delta` — mức delta trung bình tối thiểu để cận t vượt `−3 pp` ở 7 (`holdout`), 8 (`external`) và 12 (`visa`) nhóm nếu độ lệch chuẩn giữ như trên dev.
* **Thang tham chiếu (`prototype_contrasts.csv`):** `ladder_selection_quantization` (ứng viên − `pool_full` cùng chiều), `ladder_pool` (`pool_full` − `pca_full`). Cặp `pca_full` − full cùng backbone nằm ở loại tham chiếu `same_backbone`.
* **Kiểm kê dữ liệu (`python -m study.audit`):** số ảnh `build`, `calibration`, test chuẩn, test lỗi và số vùng `small`/`medium`/`large` theo nhóm; `subcell_components` đếm vùng nhỏ hơn một ô lưới 28 × 28 (`1/784` ≈ 0,128% diện tích ảnh). Công cụ chỉ đọc mask, không dùng điểm mô hình.
* **Chuyển dịch vùng (`component_transitions.csv`):**
  * Quy ước một thành phần được tính là "phát hiện" khi `recall >= 50%`. Đếm `both_pass`, `lost` (full phát hiện nhưng nén bỏ sót), `gained` (full bỏ sót nhưng nén phát hiện) và `neither_pass`.
* **Cơ chế sai số trên ảnh chuẩn (`coverage` trong JSON từng lượt):**
  * Với các biến thể cùng không gian (không PCA): `normal_score_mae`, `normal_score_error_p95`, `normal_score_signed_shift` so với lưới điểm calibration của `full FP32`.
  * Với biến thể gom cụm (`emeans_*` / `lloyd_greedy`): `witnessed_centers`, `small_isolated_centers`, `single_image_suspects`, `effective_expansion`, `zero_support_centers_selected`.

---

## 4. Nhóm độ đo bộ nhớ và tốc độ

| Nhóm | Tên cột (`runs.csv` / `variants.csv`) | Ý nghĩa và phạm vi đo chính xác |
| --- | --- | --- |
| **Lưu trữ triển khai (thuộc trần byte)** | `bank_bytes`, `pca_bytes`, `artifact_bytes` | Tổng dung lượng thực của tệp `.bank` (hoặc `.npz` với `LEGACY`) cộng tệp `.pca` trên đĩa. `artifact_bytes` là đại lượng bị khóa cứng `<= budget`. |
| **Tỷ lệ nén & mật độ mẫu** | `bank_fraction_of_full`, `artifact_fraction_of_full`, `n_vectors` | Tỷ lệ dung lượng so với bank `full FP32` cùng backbone, và số lượng prototype/vector lưu được trong trần byte đó. |
| **Bộ nhớ giải mã & runtime** | `runtime_memory.bank_decoded_fp32_bytes` | Kích thước lý thuyết nếu giải mã toàn bộ `n_vectors` hàng sang `FP32` (`n_vectors × dim × 4` byte). |
| | `runtime_memory.cuda_resident_bytes`, `runtime_memory.cuda_peak_allocated_bytes` | Bộ nhớ GPU do bank đã prepare chiếm giữ và đỉnh bộ nhớ CUDA cấp phát trong lượt quét batch-1 test (bằng `None` khi chạy CPU). |
| | `runtime_memory.process_rss_bytes`, `runtime_memory.process_peak_rss_bytes` | Working set hiện tại và đỉnh RSS cộng dồn của tiến trình Python (`GetProcessMemoryInfo` trên Windows / `ru_maxrss` trên POSIX). |
| | `runtime_memory.encoder_param_count`, `runtime_memory.encoder_param_bytes` | Tổng số tham số và dung lượng trọng số của encoder (`WRN50-2`, `DINOv2-S/14`, hoặc tổng cả 2 với `fusion`), tách riêng khỏi trần byte của bank. |
| **Tốc độ** | `timing.search_median_ms`, `timing.search_p95_ms` | Thời gian quét 1-NN batch-1 (sau 1 ảnh warm-up) từ **đặc trưng đã cache** (gồm chiếu PCA NumPy trên CPU nếu có), **không** gồm encoder, resize native và disk I/O. |
| | `timing.encoder_ms_per_image`, `timing.estimated_e2e_ms_per_image` | Thời gian chạy encoder trung bình mỗi ảnh lúc tạo cache đặc trưng, và ước lượng độ trễ tổng (`encoder + search_median_ms`). |
| | `timing.bank_fit_persist_reload_s` | Tổng thời gian dựng bank/PCA, ghi đĩa và đọc lại từ đĩa. |
