# Báo cáo Kỹ thuật Chi tiết: Thử nghiệm 4 Phương án & Khóa Mô hình `Multiscale-Subspace v2`

**Phiên bản:** `v2.0.0` (`multiscale-subspace-public`) · **Ngày hoàn tất:** 02/12/2026  
**Phạm vi kiểm chứng:** **5 bộ dữ liệu công nghiệp** (**VisA 12L**, **MVTec AD 15L**, **KolektorSDD2**, **Magnetic Tile**, **BTAD 3L** — tổng **32 lớp**), đủ **5 seeds (`0–4`)** cho cả **3 bậc (`v2-S/14`, `v2-B/14`, `v2-Dual`)** (`480 / 480` bank `v2`), **19 mô hình** trên BTAD, kiểm toán mask **`512×512` VisA**, audit hội tụ **`SuperSimpleNet-WRN50` / `RD4AD-200ep`**, và **profiling đồng chuẩn FP16 (`3 trials × 100 pure-forward`)**.

![Định vị lỗi nhỏ từng lớp qua 5 seeds](../assets/multiscale-localization.png)

![Biên Pareto Hiệu năng vs Tài nguyên FP16 trên VisA](../assets/multiscale-pareto.png)

---

## 1. Kết quả Thử nghiệm Đối đầu 4 Phương án (Trên Tập Phát triển `VisA + MVTec`, Không Rò rỉ Tập Mù)

Để trả lời thực nghiệm *"chọn phương án nào tốt nhất"*, chúng tôi đánh giá từng phương án độc lập lẫn tổ hợp hiệp đồng (`outputs/v2-tournament/tournament_summary.csv` & `winner_selection.json`), giữ nguyên **3 tập mù** (`KolektorSDD2`, `Magnetic Tile`, `BTAD`) ở ngoài vòng chỉnh cấu hình:

| Phương án thử nghiệm | Thay đổi kỹ thuật chính | Tác động thực nghiệm trên `VisA (12L)` & `MVTec (15L)` | Phán quyết |
| :--- | :--- | :--- | :---: |
| **PA 1 *(Định vị & Hình học Không gian con)*** | Trung bình dày 5 block **`(5,6,7,8,9)`**, hiệu chỉnh co cụm **`alpha = 0.16`** (`0.16` vị trí + `0.84` pooled), làm mượt nhẹ **`0.25 * blur(k=3, σ=2.0)`** | Ban đầu thử 4 block `(5..8)` làm tụt bề mặt MVTec (`leather` `-7.61 pp`, `carpet` `-3.94 pp` `PxAP`) và `pcb4`; giữ đủ 5 block `(5..9)` vừa hồi phục texture vừa nâng `pcb4` (`+1.89 pp` `SP5`), `pcb2` (`+3.0 pp` `PxAP`), `VisA` (`+1.30 pp` `SP5`, `+1.82 pp` `PxAP`). | **CHỌN** *(5 block + `alpha=0.16` + blur `0.25`)* |
| **PA 2 *(Global `I-AUROC` & Bất thường Quang học)*** | Tận dụng **cùng 1 pass `392 px`** lấy thêm 2 block nông `(1,3)` (mean+std) + sâu `(5..9)` (`prefix+patch`), chấm 2 PCA `INT8` (`k=14, 10`) + đa phân vị (`0.2% / 1% / 3%`) + `softplus` upper-tail | Nâng `Image AUROC` trên hầu hết lớp khó (`pcb2` `+3.18 pp`, `VisA` `+0.39 -> +0.96 pp`, `Magnetic Tile` `+1.25 -> +1.29 pp`) với **0 B trọng số encoder thêm** và gần như 0 ms trễ phụ. | **CHỌN** |
| **PA 3a *(Tăng tốc Tối ưu TensorCore)*** | Chuyển phép chiếu subspace sang **FP16 TensorCore GEMM** + khai triển chuẩn Euclid bình phương thay `torch.cdist` theo chunk FP32 | Giảm `fwd` từ `46.6 / 47.3 ms` xuống `42.3 / 45.3 ms` ngay ở prototype và **triệt tiêu** chi phí phụ thêm khi lên 5 block + `GlobalHeadV2` (`max |diff|` giữ nguyên bảo toàn độ chính xác). | **CHỌN** |
| **PA 3b *(Tăng tốc `ROI-Zoom K=2`)*** | Chỉ phóng đại `392×392` ở 2 vùng đỉnh từ bản đồ thô thay vì chạy cả khung `784×784` | Tốc độ nhanh gần `2×` (`21.4–30.4 ms`), nhưng **`Small-AUPRO@0.05` sụp giảm `-13.80 pp` tới `-15.03 pp`** (`81.84% -> 66.81%` VisA; `84.91% -> 71.11%` MVTec) vì lỗi `1 px` không nổi bật trên lưới thô `392 px`. | **BÁC BỎ** |
| **PA 4 *(Mở rộng BTAD Mù, Baseline Công bằng & Gói Public)*** | Tích hợp **BTAD** (SHA-256 `461c9387...`, xử lý `valid_loc_mask` cho `1+10` mask rỗng chính thức), chạy `SuperSimpleNet` + `RD4AD-200ep`, đóng gói **`ms_subspace` MIT** | Chứng minh **`Multiscale-Subspace v2`** đứng **#1 tuyệt đối trên cả 4 thước đo ở BTAD**, giữ vững ngôi đầu trên `512×512` VisA (`83.44%`), và sẵn sàng công bố public (`3/3` `unittest OK`). | **CHỌN** |

**Kết luận lựa chọn:** Tổ hợp **`Multiscale-Subspace v2 = PA 1 + PA 2 + PA 3a`** (được kiểm chứng trên tập mù theo **PA 4**) là **phương án thắng áp đảo toàn diện**, với **`v2-B/14`** là flagship cân bằng tốt nhất và **`v2-S/14`** là flagship siêu nhẹ (`35.31 MiB`).

---

## 2. Tổng hợp 5 Bộ Dữ liệu × 5 Seeds (`v1` vs `v2` & Đối chứng SOTA)

- **VisA (12L · 5 seeds):** `v2-B/14` đạt **`81.98 ± 0.26%`** `SmallPRO@5` (thắng **12/12 lớp** vs `Dinomaly-B14` `74.46%`, `Holm p = 0.00293`; thắng **11/12** vs `RAD-DINOv3` `70.98%`, `Holm p = 0.00293`), `PRO@30` **`96.88%`**, `Pixel AP` **`47.78%`**, `I-AUROC` **`96.89 ± 0.18%`** (`+0.39 pp` so với `v1`, thu hẹp khoảng cách với `Dinomaly-B14` còn `-0.48 pp` `Holm p = 0.798`). `v2-Dual` đạt `I-AUROC` **`97.24%`** và **`56.66%` `Pixel AP`** (`+9.46 pp` trước `Dinomaly-B14`, `Holm p = 0.0205`).
- **MVTec AD (15L · 5 seeds):** `v2-B/14` đạt **`85.06 ± 0.09%`** `SmallPRO@5` (**13/15** vs `Dinomaly-B14`, `Holm p = 0.00092`; **14/15** vs `RAD-DINOv3`, `Holm p = 0.00305`), `I-AUROC` **`99.13 ± 0.10%`**, `Pixel AP` **`66.81%`** (`+1.05 pp` vs `v1`). `v2-S/14` đạt `65.69%` `Pixel AP` (`+1.27 pp` vs `v1`).
- **BTAD (Tập Mù Mới · 3L · 19 Mô hình):**
  - **`v2-S/14` (`162 KiB/lớp`, `35.8 MiB` deploy):** **#1 `I-AUROC` (`97.73 ± 0.05%`)**, `SmallPRO@5` `48.88%`, `PRO@30` `85.63%`, `Pixel AP` `71.07%`.
  - **`v2-B/14` (`461 KiB/lớp`, `139.5 MiB` deploy):** **`I-AUROC` `97.53 ± 0.07%`**, **#1 `SmallPRO@5` (`53.16 ± 0.35%`)**, **#1 `PRO@30` (`86.23%`)**, `Pixel AP` `72.88%` (vượt `Dinomaly-B14` `+9.11 pp` SP5 và `RAD-DINOv3` `+3.12 pp` SP5).
  - **`v2-Dual` (`588 KiB/lớp`):** **#1 `Pixel AP` (`73.11%`)**.
- **KolektorSDD2 & Magnetic Tile (Tập Mù · 5 seeds):** `v2-B/14` đạt **`93.35 ± 0.33%`** `SmallPRO@5` trên Kolektor (`71.85%` `Pixel AP`, `96.84%` `I-AUROC`) và **`54.79 ± 0.42%`** `SmallPRO@5` (`+1.52 pp` vs `v1`), **`89.21%`** `I-AUROC` (`+1.29 pp` vs `v1`) trên Magnetic Tile.

---

## 3. Kiểm toán `512×512` VisA, Audit Hội tụ `SuperSimpleNet` / `RD4AD-200ep` & Phần cứng FP16

1. **Mask gốc `512×512` trên VisA (`visa_highres_mask_512.csv`):** `v2-B/14` đạt **`83.44%` `SmallPRO@5`**, **`96.94%` `PRO@30`**, **`47.67%` `Pixel AP`** — vượt cả `v1-B/14` (`82.72% / 96.83% / 46.80%`), `Dinomaly-B/14` (`75.83% / 95.36% / 47.11%`) lẫn `SubspaceAD-B/14` (`75.47%`).
2. **Audit `RD4AD-WRN50-200ep` & `SuperSimpleNet-WRN50` trên 4 mục tiêu chuẩn (`bottle`, `screw`, `kolektor`, `candle`):** Tăng ngân sách train `RD4AD` lên 200 epochs / 1,200 bước cải thiện `I-AUROC` (`screw` `96.99% -> 98.20%`, `candle` `93.63% -> 94.90%`), nhưng `SmallPRO@5` (`50.37%–88.25%`) vẫn thua xa `v2-B/14` (`79.74%–94.03%`) trong khi tốn **`122.55 MiB/lớp`** (~270× bank `v2-B/14`). `SuperSimpleNet` (`16.9 MiB/lớp`) đạt `99.84%` trên `bottle` nhưng tụt mạnh ở `SmallPRO@5` (`32.47%` `bottle`, `60.78%` `kolektor`) và lỗi định hướng trên `mvtec/screw` (`46.34%` `I-AUROC`).
3. **Đo đồng chuẩn FP16 (`RTX 5070 Laptop`, `3 trials × 100 steps`):** `v2-S/14` (`107.4 MiB` VRAM, `20.5 / 24.2 ms` `bot / can` fwd), `v2-B/14` (`248.3 MiB`, `37.9 / 38.4 ms`), `v2-Dual` (`423.6 MiB`, `66.0 / 66.5 ms`).
