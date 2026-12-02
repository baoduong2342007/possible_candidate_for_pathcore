# Nén bộ nhớ tham chiếu cho định vị lỗi công nghiệp

**Câu hỏi nghiên cứu.** Khi bộ nhớ tham chiếu riêng cho mỗi sản phẩm bị giới hạn theo byte, cần tối thiểu bao nhiêu bộ nhớ để khả năng phát hiện và định vị lỗi nhỏ trên sản phẩm mới không kém đáng kể so với khi dùng toàn bộ bộ nhớ?

- **Bộ nhớ riêng cho mỗi sản phẩm** là tổng byte tệp đã lưu của bank cùng PCA, scale và metadata (`artifact_bytes`). Encoder dùng chung giữa các sản phẩm được báo riêng.
- **Không kém đáng kể** được so với bản `full FP32` (toàn bộ patch `build`) của chính sản phẩm đó. Biên, độ đo và điểm vận hành cụ thể nằm trong [giao thức](docs/protocol.md#hiệu-chuẩn-chỉ-số-và-quy-tắc-kết-luận).
- **Sản phẩm mới** là các nhóm không tham gia phát triển. Mỗi nhóm chỉ dùng ảnh bình thường của chính nó để dựng bank và hiệu chuẩn ngưỡng, còn thuật toán và siêu tham số đã khóa từ 8 nhóm `dev` của MVTec AD.

**Câu hỏi phụ.**

1. **Đường suy giảm.** Khi giảm dần bộ nhớ, chất lượng ở lỗi nhỏ giảm theo dạng nào, và lỗi nhỏ có bị ảnh hưởng sớm hoặc nặng hơn lỗi vừa và lớn không?
2. **Độ ổn định giữa các sản phẩm.** Mức bộ nhớ tìm được có đúng với phần lớn sản phẩm mới, hay chỉ đúng khi lấy trung bình?
3. **Cách chọn mẫu.** Ở cùng mức bộ nhớ, cách chọn và nén mẫu nào giữ lỗi nhỏ tốt hơn? Các cách được so gồm greedy trực tiếp (`pca_greedy`), gom cụm `e-means` rồi chọn coreset có giảm trọng số tâm chỉ có 1 ảnh hỗ trợ (`emeans_soft`), bank đoạn biến thiên (`segment_hybrid`) và ứng viên gốc `centroid+coreset`, cùng các lựa chọn backbone, PCA và lượng tử.

Suite `prototype-search` trả lời câu hỏi chính và câu hỏi phụ 1–2. Suite `prototype` và `segment` trả lời câu hỏi phụ 3.

Gói `study/` khóa cấu hình từ `dev` (8 nhóm MVTec AD) rồi kiểm chứng trên bốn pha giữ lại gồm `holdout` (7 nhóm MVTec AD), `external` (8 nhóm MVTec AD 2 `test_public`), `visa` (12 nhóm VisA) và `ksdd2` (1 miền bề mặt KolektorSDD2). `centroid+coreset/` chứa ứng viên gốc của repo. `frontier/` chứa adapter chấm đối chứng ngoài, gồm Dinomaly2-B single-class trên VisA. Giao thức v2 đã được kiểm bằng test offline. Benchmark ảnh thật trên GPU đang chờ chạy.

- [Thiết kế thí nghiệm, đối chứng, tiêu chí kết luận và hình cần báo cáo](docs/protocol.md)
- [Giải thích chi tiết toàn bộ độ đo chất lượng, bộ nhớ và tốc độ](docs/metrics.md)
- [Đối chiếu tài liệu gốc và vai trò từng paper](docs/evidence.md)
- [Ứng viên PCA → e-means → coreset và thiết kế ablation](docs/prototype.md)
- [Quét PCA, kiểu lưu và coreset theo ngân sách](docs/prototype.md#tìm-cấu-hình-theo-từng-ngân-sách)
- [Setup và chấm đối chứng ngoài](frontier/README.md)

## Bộ dữ liệu và cách chia mẫu

Mọi pha đều kiểm tra mã băm SHA-256 nội dung để đảm bảo không trùng ảnh giữa `build`, `calibration` và `test` ([study/data.py](study/data.py), [study/protocol.py](study/protocol.py)):

| Pha | Bộ dữ liệu | Số nhóm | Danh sách nhóm trong code | Chia ảnh chuẩn (`build` / `calibration`) |
| --- | --- | ---: | --- | --- |
| `dev` | MVTec AD | 8 | `bottle`, `cable`, `carpet`, `grid`, `hazelnut`, `leather`, `metal_nut`, `pill` | Sắp xếp `train/good` theo SHA-256 `("normal-v1/" + id)`: `max(2, round(0.20·N))` cho `calibration`, phần còn lại (~80%) cho `build` |
| `holdout` | MVTec AD | 7 | `capsule`, `screw`, `tile`, `toothbrush`, `transistor`, `wood`, `zipper` | Giống `dev` (~20% `calibration`, ~80% `build`) |
| `external` | MVTec AD 2 (`test_public`) | 8 | `can`, `fabric`, `fruit_jelly`, `rice`, `sheet_metal`, `vial`, `wallplugs`, `walnuts` | Dùng toàn bộ `train/good` làm `build`; dùng `validation/good` làm `calibration` |
| `visa` | VisA | 12 | `candle`, `capsules`, `cashew`, `chewinggum`, `fryum`, `macaroni1`, `macaroni2`, `pcb1`, `pcb2`, `pcb3`, `pcb4`, `pipe_fryum` | Hỗ trợ `split_csv/1cls.csv` hoặc `VisA_pytorch/1cls`; chia `train` chuẩn như AD 1 (~20% `calibration`, ~80% `build`) |
| `ksdd2` | KolektorSDD2 | 1 | `surface` | Đọc `train/` & `test/`; chỉ nhận ID bằng chữ số và yêu cầu mask `*_GT.*`. Train chuẩn có 2.085 ảnh trong split chính thức |

## Các pipeline mô hình trong code

1. **Trích xuất đặc trưng dùng chung ([study/features.py](study/features.py)):** Resize toàn khung ảnh RGB (bilinear) về `392×392` tạo lưới `28×28`, vector đầu ra `384` chiều chuẩn hóa L2:
   - `cnn`: `WideResNet-50-2` (`IMAGENET1K_V1`), `layer2` (`512→128`) và `layer3` (`1024→256`), `avg_pool2d(3, stride=1, padding=1)`, nội suy bilinear về `28×28`, gộp nhóm kênh thành `384` chiều.
   - `vit`: `facebook/dinov2-small` (revision ghim `ed25f3a31f01632728cabb09d1542f84ab7b0056`), token patch `28×28`, `384` chiều.
   - `fusion`: gộp cặp kênh mỗi nhánh (`cnn`, `vit`) về `192` chiều, chuẩn hóa L2 từng nhánh rồi nối và chuẩn hóa L2 thành `384` chiều.
2. **Pipeline đề xuất chính (`emeans_soft`, [study/prototype.py](study/prototype.py)):**
   - Lấy mẫu tối đa `32.768` patch từ `build` theo seed → fit PCA không whitening (mặc định `64` chiều; lưu `mean` FP32 + `basis` FP16 định dạng `PCPCA001` và dùng chính `basis` đã làm tròn).
   - Gom cụm bằng FAISS `NumpyEmeans` (`5` epoch) với `K = min(4M, max(M, len(pool) // 2))` → gán lại patch vào tâm (`faiss.knn`) để đếm `patch_counts` và số ảnh chuẩn độc lập `image_counts`.
   - Gắn cờ tâm có `patch_counts <= quantile(0.10)` và khoảng cách tới tâm gần nhất `> quantile(0.90)`; nếu `image_counts <= 1`, giảm trọng số chọn xuống `0.50`.
   - Chọn `M` tâm bằng greedy farthest-first (`greedy_order`, chiếu ngẫu nhiên ±1 xuống 16D khi chiều > 16) → lượng tử hóa đối xứng theo kênh (`INT8` mặc định, hoặc `FP32`/`FP16`/`INT4`), lưu dạng `PCBANK01` sao cho `bank_bytes + pca_bytes <= budget`.
   - Suy luận: chiếu PCA trên CPU NumPy (nếu dùng PCA) → tìm 1-NN Euclid chính xác trên toàn bộ `M` hàng tái tạo (CPU `float64` hoặc CUDA `float32`) → nội suy bilinear về kích thước ảnh gốc.
3. **Ứng viên gốc của repo (`centroid+coreset/` — nhóm `LEGACY` trong [study/runner.py](study/runner.py)):**
   - `centroid_supported_tail`, `centroid_supported`, `centroid_farthest`, `centroid_supported_tail_raw`: dùng đặc trưng `384` chiều lưu `FP16` + `support_offsets` `FP16` (`.npz`), tách nội bộ ~12,5% ảnh `build` làm `probe` (`max_bank_pool = 32768`, `centroid_candidates = 4096`, tìm 1-NN trên CPU `float64`).
4. **Các đối chứng nội bộ khác ([study/bank.py](study/bank.py), [study/prototype.py](study/prototype.py)):**
   - `full` (`FP32` toàn bộ patch `build`), `random`, `greedy` (pool tối đa `32.768`), `centroid` (phân đôi cụm theo phương sai), `pca_greedy`, cùng các biến thể ablation ở `256 KiB` (`emeans_only`, `emeans_greedy`, `emeans_hard`, `emeans_soft_count`, `lloyd_greedy`, `emeans_late`).
5. **Mô hình mới: Bank đoạn biến thiên xác nhận đa ảnh + patch (`segment_hybrid`, [study/segment.py](study/segment.py)):**
   - **Công năng:** Mô hình hóa dải biến thiên liên tục của mỗi cụm bằng đoạn thẳng 1D có mặt nạ xác nhận từ nhiều ảnh chuẩn để nén nhiều biến thể chuẩn vào một bản ghi (`70` B ở `PCA32`), đồng thời giữ nguyên khoảng trống chưa từng được quan sát để không kéo tụt điểm lỗi nhỏ (`small_pro` / `small_aupro`), và cho đoạn thẳng cạnh tranh trực tiếp với patch thật theo hiệu quả giảm sai lệch trên mỗi byte.
   - **Cơ chế kỹ thuật (`SegmentFit` & định dạng `PCSEGB01`):**
     - Tách nội bộ ~`12,5%` ảnh `build` làm `probe` (giữ nguyên tính `normal-only`, không chạm `calibration`), fit `PCA32` (`26.128` B) trên phần `core` (`<= 32.768` patch), ước lượng $\varepsilon$ bằng phân vị `0,90` của khoảng cách 1-NN giữa các cặp ảnh `build` khác nhau.
     - Gom `core` bằng `e-means` (`K <= 1.024`, tối thiểu `16` patch/cụm), lấy tâm $c$ và trục chính cục bộ đầu tiên $u$, chia đoạn $[t_{\min}, t_{\max}]$ thành `16` đoạn con. Lượng tử hóa và giải mã đúng về tọa độ suy luận (`c` INT8 + `scale_c`, `u` INT8 + `scale_u` chuẩn hóa đơn vị sau giải mã, `t_min/t_max` FP16, mặt nạ `16` bit = `70` B/bản ghi), chỉ bật những bit mà **ít nhất 2 ảnh chuẩn khác nhau** cùng có patch nằm cách cả hai đầu đoạn giải mã tối đa $\varepsilon$ (bảo đảm bất đẳng thức chặn dưới $d_{\text{seg}} \ge d_{\text{full}} - \varepsilon$).
     - Cho tập đoạn đã xác nhận (`70` B) và tập patch rời INT8 (`32` B, ứng viên `greedy` tối đa `4.096` điểm) cạnh tranh bằng lazy greedy theo mức giảm sai số bình phương so với bank `full` trên `probe` chia cho chi phí byte biên (cộng phụ phí scale `256` B / `128` B ở bản ghi đầu tiên). Nếu ngân sách còn dư sau khi `probe` bão hòa, điền phần còn lại bằng các patch `core` xa nhất chưa dùng để không bỏ phí trần byte.
     - **Biến thể kiểm định nhân quả (`segment_unmasked`):** Dùng **chính bank đoạn + patch đã chọn** ở `256 KiB` nhưng bật cả `16` bit mặt nạ (`0xFFFF`) để kiểm tra trực tiếp xem việc chặn khoảng trống đa ảnh có giúp giữ `small_pro` và `small_aupro` ở FPR thấp không.

## Thiết kế thí nghiệm so sánh

- **4 nhánh suite (`--suite`) và seed:** Mọi lượt dùng 3 seed `13, 37, 73` (`full FP32` fit với seed `0` và dùng lại qua 3 seed):
  - `core` (`29` cấu hình/nhóm/seed ở `32, 128, 512, 2.048 KiB`), `locked` (tối đa `4` lựa chọn từ `dev` + `cnn__full__fp32`), `all` (`49` cấu hình trên `dev`/`holdout` gồm `rows128`, `vit`/`fusion` `full` và `greedy FP16`, nhóm `supported*`).
  - `prototype` (`45` cấu hình trên `dev`/`holdout` ở `64, 128, 256, 512 KiB`, gồm đủ 2^2 − 1 backbone `cnn`/`vit`/`fusion` ở cả 4 trần và ablation chọn cụm ở `256 KiB`; `14` cấu hình trên `external`/`visa`/`ksdd2`).
  - `prototype-search` (`149` cấu hình trên `dev` ở `64, 128, 256, 512 KiB`, quét lưới hữu hạn từ PCA `0/16/32/64/128` và `FP32/FP16/INT8/INT4` — đủ cả 4 kiểu lưu tại mốc `256 KiB` — cùng 2^2 − 1 backbone ở cả 4 trần và `expansion ∈ {2, 4, 8}` tại `128 KiB`), khóa các vai trò (`winner`, `greedy`, `clustered`, `matched_greedy` — tối đa 3 cấu hình nén phân biệt mỗi trần) cùng các `full FP32` liên quan để xác nhận trên các pha giữ lại.
  - `segment` (`16` cấu hình/nhóm/seed ở `64, 128, 256, 512 KiB`): gồm `cnn__full__fp32`, `fusion__full__fp32`, ba cấu hình `PCA32 + INT8` (`pca_greedy`, `emeans_soft`, `segment_hybrid`) tại cả 4 trần, cùng hai đối chứng tại `256 KiB` là `segment_unmasked` (`PCA32`) và `emeans_soft` (`PCA64`). Khóa cứng `segment_hybrid` ở cả 4 trần để xác nhận trên `holdout`, `external`, `visa`, `ksdd2`.
- **Khóa giao thức (`lock.json`):** `python -m study lock` kiểm toàn vẹn tệp, SHA-256 mã nguồn (`implementation_digest`) và kết quả `dev`; các pha `holdout`, `external`, `visa`, `ksdd2` chỉ chạy khi khớp khóa.
- Chấm đối chứng ngoài trên cùng `calibration`, `test` và mask gốc. FAISS PQ (MoViAD `ProductQuantizer`, 8 subspaces, FAISS PQ ADC 1-NN) tính cả index và PCA vào trần. Đối chứng chất lượng hệ thống gồm PatchCore full-frame, SuperADD, RoBiS, ISVL++ trên AD 2 và Dinomaly2-B single-class trên VisA. [Lệnh chạy và ma trận theo tập](frontier/README.md)
- **Quy tắc kết luận (`decision.json`):** Hiệu chuẩn ngưỡng `1%` FPR trên `calibration`; `small_pro` tính trên thành phần liên thông 8 hướng diện tích `<= 0,1%` ảnh gốc; đạt trần khi `artifact_bytes <= budget`, `>= 5` nhóm ghép cặp, `full small_pro >= 20%`, cận dưới Student-t một phía cấp nhóm (`α = 0,05`, kiểm các trần theo thứ tự cố định từ lớn đến nhỏ và dừng ở trần đầu tiên không đạt) của cả `small_pro` và `small_aupro` `>= -3` điểm phần trăm so với **cả `cnn__full__fp32` lẫn `full FP32` cùng backbone**, và `normal_fpr <= 2%` (tăng `<= +1` điểm phần trăm). Gate small-AUPRO dùng delta bảo thủ từ cận histogram.

## Cài đặt trên máy chạy

Giải nén bản bàn giao rồi mở terminal tại thư mục chứa README. Dùng Python 3.12. Ví dụ dưới đây dùng GPU NVIDIA với driver tương thích CUDA 12.6. GPU RTX 50 series (Blackwell) cần wheel `cu128` thay cho `cu126`, cùng phiên bản torch. Khi kiểm offline trên CPU, đổi chỉ mục wheel thành `cpu`.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r study/requirements.txt
.\.venv\Scripts\python.exe -m pip install -e './centroid+coreset'
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

**Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r study/requirements.txt
python -m pip install -e './centroid+coreset'
python -m unittest discover -s tests
```

Các lệnh tiếp theo dùng `python` của môi trường trên. Trên PowerShell, thay `python` bằng `.\.venv\Scripts\python.exe` nếu venv chưa kích hoạt. Trước lượt GPU, chạy `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`. Kết quả cần có `True`.

Mỗi suite mặc định lưu cache đặc trưng trong `<out>/_cache`. Thêm `--cache <thư mục>` vào `python -m study run` để các suite dùng chung một cache; chữ ký cache gồm môi trường và batch size nên dùng chung an toàn. Trước khi khóa, `python -m study.audit --phase dev --data data/mvtec_ad` ghi `results/audit/dev.csv` gồm số ảnh và số vùng small/medium/large theo nhóm, chỉ đọc từ mask.

Tải dữ liệu từ chủ sở hữu và giải nén sao cho tồn tại các thư mục sau.

| Pha | Vị trí ví dụ | Bố cục cần có |
| --- | --- | --- |
| `dev`, `holdout` | `data/mvtec_ad` | `bottle/train/good/`, `bottle/test/`, `bottle/ground_truth/` |
| `external` | `data/mvtec_ad2` | `can/train/good/`, `can/validation/good/`, `can/test_public/ground_truth/` |
| `visa` | `data/visa` | `split_csv/1cls.csv` và ảnh gốc, hoặc thư mục dữ liệu chuyển đổi `VisA_pytorch/1cls` |
| `ksdd2` | `data/ksdd2` | `train/` và `test/`; mỗi ảnh ID số có tệp `*_GT.png` tương ứng |

CNN và DINOv2 tải trọng số ở lần đầu. Đặt cache và output trên ổ còn đủ chỗ cho bank, đặc trưng và score grid. Nguồn tải và wheel. [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) · [MVTec AD 2](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2) · [VisA](https://github.com/amazon-science/spot-diff) · [KolektorSDD2](https://www.vicos.si/resources/kolektorsdd2/) · [Wheel PyTorch](https://pytorch.org/get-started/previous-versions/)

## Chạy theo thứ tự

**1. Pilot trên `dev` với một nhóm và một seed.** Lệnh này dựng hai full FP32, greedy, e-means và đối chứng đếm patch ở 256 KiB. Đọc JSON trong `results/pilot-v2/dev/bottle/13/` để xem `artifact_bytes`, `calibration_fpr`, số vùng nhỏ và số tâm mà quy tắc đếm ảnh đối xử khác. Có thể lặp trên `carpet` để kiểm thêm texture. Pilot ghi vào một thư mục riêng.

```bash
python -m study run --phase dev --suite prototype --data data/mvtec_ad --device cuda --category bottle --seed 13 --out results/pilot-v2 --variant fusion__pca_greedy__int8__262144 --variant fusion__emeans_soft__int8__262144 --variant fusion__emeans_soft_count__int8__262144
```

**2. Chạy đủ `dev` và khóa cả hai phép thử trước khi chấm `holdout`.** `prototype-search` trả lời câu hỏi chính trên 4 trần byte. `prototype` trả lời câu hỏi phụ 3 với cặp cố định ở 256 KiB. Chọn batch size phù hợp trong pilot, rồi dùng cùng môi trường và batch size trong từng ma trận. Có thể chia lượt theo `--category` hoặc `--seed`. Mỗi thư mục nhóm dùng một tiến trình tại một thời điểm. Dùng thư mục output mới nếu đang có kết quả từ giao thức cũ.

```bash
python -m study plan --phase dev --suite prototype-search
python -m study run --phase dev --suite prototype-search --data data/mvtec_ad --device cuda
python -m study lock --suite prototype-search
python -m study run --phase dev --suite prototype --data data/mvtec_ad --device cuda
python -m study lock --suite prototype
```

**3. Chấm và xuất báo cáo trên các pha đã khóa.**

```bash
python -m study run --phase holdout --suite prototype-search --data data/mvtec_ad --device cuda
python -m study report --phase holdout --suite prototype-search
python -m study run --phase holdout --suite prototype --data data/mvtec_ad --device cuda
python -m study report --phase holdout --suite prototype
python -m study run --phase external --suite prototype-search --data data/mvtec_ad2 --device cuda
python -m study report --phase external --suite prototype-search
python -m study run --phase external --suite prototype --data data/mvtec_ad2 --device cuda
python -m study report --phase external --suite prototype
```

Với VisA hoặc KolektorSDD2, dùng cùng suite và khóa. Thay `--phase` và `--data` theo bảng ở trên. Đọc KolektorSDD2 như kiểm chứng mô tả trên một miền. Suite `core` và `all` dùng để phân tích CNN và các đối chứng bổ sung ở lưới byte khác. [Giao thức](docs/protocol.md)

**4. Chạy và thiết lập mô hình mới `--suite segment` (`results/bank-segment`).** Không cần cài thêm gói ngoài môi trường chuẩn ở trên (`torch`, `torchvision`, `faiss-cpu`, `numpy`, `scipy`, `pillow`). Bước pilot trên `bottle` giúp kiểm tra `n_segments`, `n_patches`, `mean_active_bits` và `epsilon` trong khóa `coverage` của tệp JSON kết quả trước khi chạy toàn bộ:

```bash
# Xem ma trận 16 cấu hình × 3 seed và chạy pilot 1 nhóm ở 256 KiB
python -m study plan --phase dev --suite segment
python -m study run --phase dev --suite segment --data data/mvtec_ad --device cuda --category bottle --seed 13 --out results/pilot-segment --variant fusion__pca_greedy__int8__262144__pca32 --variant fusion__emeans_soft__int8__262144__pca32 --variant fusion__segment_hybrid__int8__262144__pca32 --variant fusion__segment_unmasked__int8__262144__pca32

# Chạy đủ dev và khóa giao thức cho toàn bộ 4 trần 64/128/256/512 KiB
python -m study run --phase dev --suite segment --data data/mvtec_ad --device cuda
python -m study lock --suite segment
python -m study report --phase dev --suite segment

# Kiểm chứng trên holdout, MVTec AD 2, VisA và KSDD2
python -m study run --phase holdout --suite segment --data data/mvtec_ad --device cuda
python -m study report --phase holdout --suite segment
python -m study run --phase external --suite segment --data data/mvtec_ad2 --device cuda
python -m study report --phase external --suite segment
python -m study run --phase visa --suite segment --data data/visa --device cuda
python -m study report --phase visa --suite segment
python -m study run --phase ksdd2 --suite segment --data data/ksdd2 --device cuda
python -m study report --phase ksdd2 --suite segment
```

## Kiểm chứng và nhận kết quả

```bash
python -m study verify --phase holdout --suite prototype-search
python -m study verify --phase holdout --suite prototype
python -m study verify --phase external --suite prototype-search
python -m study verify --phase holdout --suite segment
```

`report` kiểm artifact như `verify` trước khi xuất báo cáo. Giữ `lock.json`, JSON từng lượt, CSV, hình PNG và `decision.json`. Câu hỏi chính nằm trong `results/bank-prototype-search/holdout/report/decision.json`. Câu hỏi phụ 3 nằm trong khóa `prototype_vs_pca_greedy_at_256_kib` ở `results/bank-prototype/holdout/report/decision.json`. Với `--suite segment`, kiểm tra kết quả giữ trần và khóa `segment_contrasts_at_256_kib` (so `segment_hybrid` với `pca_greedy`, `emeans_soft` và `segment_unmasked`) trong `results/bank-segment/holdout/report/decision.json` và `prototype_contrasts.csv`. Trạng thái `aupro_resolution_limited` cho biết dữ liệu histogram chưa đủ để xác nhận trần theo cận bảo thủ. Đọc báo cáo tập ngoài riêng. [Hướng dẫn đọc từng tệp](docs/protocol.md#đọc-kết-quả-và-vẽ-hình) · [Đối chứng ngoài](frontier/README.md)

Thư mục dữ liệu và kết quả được bỏ qua bởi Git. Phần bàn giao công khai chứa mã và tài liệu. Hình ví dụ được tạo cục bộ từ ảnh benchmark và cần xử lý theo điều khoản của bộ dữ liệu trước khi công bố.
