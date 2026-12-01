# Đối thủ bên ngoài cho bài đo nén bank

Thư mục này chứa adapter, nguồn gốc mã và lệnh chạy. `upstream/` là các checkout ghim commit trong [sources.json](sources.json) và trong adapter Dinomaly2. `work/` chứa dữ liệu staging và sản phẩm trung gian. `exports/` chứa score map và tệp mô hình cần tính byte. Ba thư mục này được Git bỏ qua.

## Ma trận đối chứng

| Đối thủ | MVTec AD, holdout | MVTec AD 2, public | VisA | KSDD2 | Kiểu đối chiếu |
| --- | --- | --- | --- | --- | --- |
| SuperADD | Dựng lại theo seed | Bank tác giả hoặc dựng lại theo seed | Dựng lại theo seed | Dựng lại theo seed | Chất lượng hệ thống |
| RoBiS | Fit lại theo seed | Checkpoint tác giả hoặc fit lại theo seed | Fit lại theo seed | Fit lại theo seed | Chất lượng hệ thống |
| ISVL++ | — | Checkpoint tác giả cố định | — | — | Chất lượng hệ thống |
| Dinomaly2-B single-class | — | — | Fit riêng từng nhóm theo seed | — | Chất lượng hệ thống |
| PatchCore full-frame | Dựng lại theo seed | Dựng lại theo seed | Dựng lại theo seed | Dựng lại theo seed | Mã `patchcore-inspection` 1024D, resize toàn khung |
| FAISS PQ cùng trần | Dựng theo seed | Dựng theo seed | Dựng theo seed | Dựng theo seed | Cùng trần byte, ảnh build, backbone và PCA của ứng viên đã khóa |

Đối thủ nhận đúng nhóm và danh sách ảnh `build` của pha tương ứng khi fit lại, với các seed 13, 37 và 73. Chốt cấu hình trước khi chấm mask test. Bản checkpoint/bank tác giả được ghi là `fixed`, với phạm vi fit của lần công bố. Toàn bộ mô hình dùng cùng ảnh calibration và cùng ảnh test để chấm. Mỗi mô hình nhận một ngưỡng từ ảnh chuẩn ở FPR mục tiêu 1%. Kết quả gồm PRO, AU-PRO@5%, FPR và các tầng **overall / small / medium / large**.

## 1. Setup nguồn và staging

Từ thư mục gốc project, dùng môi trường nghiên cứu đã cài theo [README](../README.md). Sau khi hoàn tất dev và khóa suite `prototype-search`:

```bash
python -m frontier.workspace fetch
python -m frontier.workspace prepare --study-out results/bank-prototype-search --phase holdout --data data/mvtec_ad --stage frontier/work/ad1
python -m frontier.workspace prepare --study-out results/bank-prototype-search --phase external --data data/mvtec_ad2 --stage frontier/work/ad2
```

`fetch` kiểm commit, áp thay đổi nguồn có thể chạy lại và giữ các thư mục môi trường độc lập. Có thể thêm `--category can` cho lượt thử. Trong staging, tất cả ảnh inference có ID số và nằm trong thư mục mà loader tác giả đọc được. Tên thư mục nội bộ `test_private` chỉ là alias loader. Pha external vẫn dùng ảnh gốc từ `validation/good` và `test_public`. Staging không chứa mask hay nhãn lỗi. Manifest gắn các alias với ID, kích thước và SHA-256 của ảnh gốc lẫn ảnh staging. Dùng thư mục stage và work mới nếu dữ liệu, code hoặc cấu hình đã đổi.

## 2. Cài ở máy chạy

Ví dụ dùng môi trường Linux/CUDA, vì các repo có bộ phụ thuộc khác nhau. Chạy các lệnh inference ở thư mục gốc project. Trên Windows, nếu dùng môi trường tương ứng, thay `bin/python` bằng `Scripts/python.exe`.

```bash
(cd frontier/upstream/superadd && uv sync --locked --all-packages)

python3.11 -m venv frontier/work/venv-robis
frontier/work/venv-robis/bin/python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
frontier/work/venv-robis/bin/python -m pip install -r frontier/upstream/robis/requirements.txt

python3.11 -m venv frontier/work/venv-isvlpp
frontier/work/venv-isvlpp/bin/python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu118
frontier/work/venv-isvlpp/bin/python -m pip install -r frontier/upstream/isvlpp/requirements.txt
```

Dùng **DINOv3 ViT-H+ weights** cho SuperADD và ISVL++, theo phiên bản yêu cầu ở repo tác giả. `--weights` trỏ tới file `.pth`. Adapter mặc định đọc mã DINOv3 từ checkout ISVL++ đã ghim. RoBiS dùng DINOv2 từ URL mà mã tác giả định sẵn và lưu theo đường dẫn cache của repo. Tải checkpoint hay bank từ các repo tác giả bên dưới. PQ chỉ cần môi trường nghiên cứu và FAISS.

## 3. Xuất score map

### AD 2 với bank hoặc checkpoint chính thức

Các ví dụ dưới đây dùng đường dẫn trọng số mẫu. Thay `/weights` bằng thư mục thật. Thư mục ISVL++ là thư mục chứa `model_can.pth` và các file tương ứng. Thư mục RoBiS chứa `can/model.pth` và các nhóm khác. SuperADD chứa `can.json`, `can.npz` và các nhóm khác.

```bash
frontier/upstream/superadd/.venv/bin/python -m frontier.native superadd --stage frontier/work/ad2 --work frontier/work/superadd-ad2 --out frontier/exports/superadd-ad2 --weights /weights/dinov3_vith16plus.pth --checkpoints /weights/superadd-banks

frontier/work/venv-isvlpp/bin/python -m frontier.native isvlpp --stage frontier/work/ad2 --work frontier/work/isvlpp-ad2 --out frontier/exports/isvlpp-ad2 --weights /weights/dinov3_vith16plus.pth --checkpoints /weights/isvlpp

frontier/work/venv-robis/bin/python -m frontier.native robis --stage frontier/work/ad2 --work frontier/work/robis-ad2 --out frontier/exports/robis-ad2 --checkpoints /weights/robis
```

Patch SuperADD lấy map liên tục trước morphology. Khi dựng lại bank, toàn bộ ảnh build được dùng làm prototype và phần ngưỡng gốc được thay bằng hiệu chuẩn chung. Với ảnh AD 1 có cạnh ngắn dưới 1024 px, adapter đệm cạnh trước tiling và cắt lại theo tọa độ native. ISVL++ giữ cách trộn reconstruction và head, lưu float32 từ bước ghép patch trước threshold và HQ-SAM. RoBiS giữ detector của tác giả, xuất score float32 trước phép chuẩn hóa theo split, rồi ghép tile theo kích thước gốc thực tế. Các kết quả này là đánh giá **score map theo giao thức chung**. Điểm Seg-F1 trong bài tác giả vẫn mang giao thức và chỉ số của lần công bố.

### AD 1, dựng lại trên ảnh chuẩn

```bash
for seed in 13 37 73; do
  frontier/upstream/superadd/.venv/bin/python -m frontier.native superadd --stage frontier/work/ad1 --work "frontier/work/superadd-ad1/$seed" --out "frontier/exports/superadd-ad1/$seed" --weights /weights/dinov3_vith16plus.pth --seed "$seed"
  frontier/work/venv-robis/bin/python -m frontier.native robis --stage frontier/work/ad1 --work "frontier/work/robis-ad1/$seed" --out "frontier/exports/robis-ad1/$seed" --seed "$seed"
done
```

Để dựng lại ở AD 2, VisA (`--phase visa`) hoặc KolektorSDD2 (`--phase ksdd2`), chỉnh stage và thư mục đầu ra tương ứng. RoBiS dùng 200 epoch theo cấu hình tác giả và là lượt nặng nhất trong ví dụ này. Với **PatchCore full-frame**, chạy trong môi trường nghiên cứu. Adapter dùng thuật toán của `amazon-research/patchcore-inspection` và resize cả ảnh về cạnh `--patchcore-size` (mặc định 224), để luôn có score map trên toàn ảnh:

```bash
for seed in 13 37 73; do
  python -m frontier.native patchcore --stage frontier/work/ad2 --work "frontier/work/patchcore-ad2/$seed" --out "frontier/exports/patchcore-ad2/$seed" --seed "$seed" --gpu 0
done
python -m study.compare --study-out results/bank-prototype-search --phase external --budget-kib 256 --data data/mvtec_ad2 --maps frontier/exports/patchcore-ad2 --reference PatchCore-full-frame --reference-mode seeded --out results/frontier/ad2-patchcore
```

### VisA với Dinomaly2-B single-class

Dùng suite `prototype` đã khóa và đầu ra ứng viên VisA ở 256 KiB. Adapter lấy mã Dinomaly2 tại commit đã ghim ở lần gọi đầu. Cài phần phụ thuộc vào môi trường nghiên cứu có sẵn PyTorch và torchvision. Tải trọng số encoder DINOv2 ViT-B/14-reg4 để dùng chung cho cả 12 nhóm và ba seed. Adapter kiểm SHA-256 của file. [Trọng số chính thức của Meta](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth)

```bash
python -m pip install -r frontier/dinomaly2/requirements.txt
python -m frontier.workspace prepare --study-out results/bank-prototype --suite prototype --phase visa --data data/visa --stage frontier/work/visa-fixed
python -m frontier.dinomaly2 --stage frontier/work/visa-fixed --weights /weights/dinov2_vitb14_reg4_pretrain.pth --seed 13 --category candle --smoke --batch-size 2 --work frontier/work/visa-dinomaly2-smoke --out frontier/exports/visa-dinomaly2-smoke
```

Lượt thử `--smoke` fit hai bước và chỉ kiểm pipeline. Chạy lệnh trong thư mục riêng như ví dụ. Lượt đầy đủ dùng GPU mặc định, mỗi nhóm một mô hình. Nếu cần giảm batch để vừa GPU, kiểm tra trong lượt thử rồi cố định cùng một batch size cho cả ba seed.

Nếu máy GPU chạy offline, chuẩn bị môi trường và trọng số trước khi ngắt mạng. Với thư mục Dinomaly2 chưa có checkout, tải commit bằng các lệnh Git sau trên máy có mạng, rồi mang cả thư mục `frontier/upstream/dinomaly2` kèm `.git` sang máy GPU. Lệnh `frontier.workspace fetch` tải các nguồn trong `sources.json`. Dinomaly2 ghim commit trong adapter để giữ tương thích với các khóa v2.

```bash
git init frontier/upstream/dinomaly2
git -C frontier/upstream/dinomaly2 fetch --depth=1 https://github.com/guojiajeremy/Dinomaly2.git d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17
git -C frontier/upstream/dinomaly2 checkout --detach FETCH_HEAD
```

```bash
for seed in 13 37 73; do
  python -m frontier.dinomaly2 --stage frontier/work/visa-fixed --weights /weights/dinov2_vitb14_reg4_pretrain.pth --seed "$seed" --work "frontier/work/visa-dinomaly2/$seed" --out "frontier/exports/visa-dinomaly2/$seed"
done

python -m study.compare --study-out results/bank-prototype --suite prototype --phase visa --budget-kib 256 --data data/visa --maps frontier/exports/visa-dinomaly2 --reference Dinomaly2-B-single-class --reference-mode seeded --comparison native --out results/frontier/visa-dinomaly2
```

Trên PowerShell, chạy lệnh `python -m frontier.dinomaly2` trong vòng `foreach ($seed in 13,37,73) { ... }`. Khi chạy lại cùng cấu hình và đường dẫn, adapter dùng lại checkpoint đã hoàn tất và kiểm hash trước khi xuất map. Mỗi seed có thư mục riêng.

Ví dụ dùng khóa của suite `prototype`. Nếu so với ứng viên của suite `prototype-search`, dùng `--suite prototype-search` khi staging và chấm, trỏ `--study-out` vào thư mục có khóa tương ứng, và tạo mới các thư mục stage, work và export.

Mỗi mô hình fit chỉ từ ảnh bình thường `build` của nhóm đó. Adapter dùng kiến trúc B, loss và bộ tối ưu của tác giả, với khoảng 74 lượt lấy mẫu trên mỗi ảnh build tính từ lịch VisA của bài. Lịch học tăng dần trong 100 bước đầu và giảm cosine tới 0,1 lần learning rate ban đầu. Toàn khung được resize về 392 × 392 để giữ tọa độ tới mask gốc. Adapter chỉ xuất map liên tục từ checkpoint cuối cho `calibration` và `test`. Phần đánh giá dùng chung mask gốc, FPR calibration mục tiêu 1% và chỉ số theo kích thước vùng. Receipt ghi commit nguồn, hash adapter, ảnh đã dùng, seed, thông tin môi trường và hash các tệp. Byte đếm trong `reference_artifact_bytes` là checkpoint bottleneck và decoder của từng nhóm. Hash và byte của encoder dùng chung nằm trong receipt.

Đưa Dinomaly2-B vào bảng chất lượng hệ thống trên VisA và giữ greedy, FAISS PQ trong các so sánh cùng trần. Khi trích điểm ở Bảng 9, ghi rõ nguồn là công bố gốc với split huấn luyện, kích thước đầu vào và bộ chỉ số riêng. [Bài báo, Bảng 9](https://arxiv.org/html/2510.17611#S4.T9) · [Mã tác giả đã ghim](https://github.com/guojiajeremy/Dinomaly2/tree/d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17)

### PQ cùng trần byte

Chạy sau khi đã có kết quả ứng viên đã khóa ở pha tương ứng. Ví dụ chọn trước mốc 256 KiB và dùng cùng `--device` và `--batch-size` như lượt ứng viên. Adapter giữ encoder, ảnh build và PCA của ứng viên, chọn patch bằng greedy, rồi dùng FAISS PQ asymmetric distance để tìm 1-NN. Bit depth được chọn từ 8 xuống 4 theo chi phí index và điều kiện fit. Index FAISS và PCA đều tính vào trần.

```bash
python -m frontier.pq --stage frontier/work/ad1 --study-out results/bank-prototype-search --budget-kib 256 --device cuda --work frontier/work/pq-ad1-256 --out frontier/exports/pq-ad1-256
python -m frontier.pq --stage frontier/work/ad2 --study-out results/bank-prototype-search --budget-kib 256 --device cuda --work frontier/work/pq-ad2-256 --out frontier/exports/pq-ad2-256
```

Ghi **FAISS PQ cùng trần** trong bảng. Adapter dùng mã đọc codec MoViAD và phép tìm FAISS ADC. PatchCore-Lite của tác giả dùng MobileNetV2, PQ 8 bit và một quy trình truy hồi khác. [Bài PatchCore-Lite](https://arxiv.org/html/2603.20288#S3.SS3) · [MoViAD](https://github.com/AMCO-UniPD/moviad)

## 4. Chấm và đọc báo cáo

```bash
python -m study.compare --study-out results/bank-prototype-search --phase external --budget-kib 256 --data data/mvtec_ad2 --maps frontier/exports/superadd-ad2 --reference SuperADD --reference-mode fixed --out results/frontier/ad2-superadd
python -m study.compare --study-out results/bank-prototype-search --phase external --budget-kib 256 --data data/mvtec_ad2 --maps frontier/exports/isvlpp-ad2 --reference ISVL++ --reference-mode fixed --out results/frontier/ad2-isvlpp
python -m study.compare --study-out results/bank-prototype-search --phase external --budget-kib 256 --data data/mvtec_ad2 --maps frontier/exports/robis-ad2 --reference RoBiS --reference-mode fixed --out results/frontier/ad2-robis
python -m study.compare --study-out results/bank-prototype-search --phase holdout --budget-kib 256 --data data/mvtec_ad --maps frontier/exports/pq-ad1-256 --reference FAISS-PQ --reference-mode seeded --comparison matched-bytes --out results/frontier/ad1-pq
python -m study.compare --study-out results/bank-prototype-search --phase external --budget-kib 256 --data data/mvtec_ad2 --maps frontier/exports/pq-ad2-256 --reference FAISS-PQ --reference-mode seeded --comparison matched-bytes --out results/frontier/ad2-pq
```

Dùng `--phase holdout --data data/mvtec_ad --reference-mode seeded` cho bản SuperADD và RoBiS dựng lại trên AD 1. `paired_metrics.csv` và `paired_categories.csv` giữ từng tầng lỗi, chênh lệch, khoảng tin cậy ghép cặp và số nhóm góp dữ liệu. `reference_runs.csv` ghi seed, byte tệp và số vùng theo tầng. Với checkpoint/bank cố định, cùng điểm tham chiếu được dùng khi ghép với ba seed ứng viên. Receipt v2 gắn map, dữ liệu, artifact, lock và seed. Byte trong bảng hệ thống phản ánh các tệp triển khai đã được kiểm hash. Các tệp khác nhau về phạm vi, chẳng hạn checkpoint hỗn hợp và bank thuần, cần được ghi rõ khi diễn giải.

- [SuperADD và ngân hàng của tác giả](https://github.com/LukasRoom/SuperADD)
- [ISVL++ và checkpoint của tác giả](https://github.com/ISVL119/isvl-plusplus)
- [RoBiS và checkpoint của tác giả](https://github.com/HUST-SLOW/RoBiS)

## Kiểm tra trước khi chạy cả bộ

`python -m unittest discover -s tests -v` kiểm staging bằng dữ liệu tổng hợp, hình học ghép tile RoBiS, map native, dung lượng index PQ và ranh giới fit cùng receipt của Dinomaly2. Chọn một nhóm mỗi bộ để xác minh adapter trên GPU trước khi chạy toàn bộ. Benchmark trên ảnh thật cần dữ liệu, trọng số và GPU.

Để chạy thêm test tích hợp Dinomaly2 trên CPU, dùng môi trường đã cài phụ thuộc ở trên và checkout đã ghim. Test gọi CLI trên ảnh tổng hợp với trọng số Meta thật, fit hai bước và kiểm các map ở kích thước gốc. Đặt `DINOMALY2_TEST_WEIGHTS` trên dòng riêng bằng `export DINOMALY2_TEST_WEIGHTS=/weights/dinov2_vitb14_reg4_pretrain.pth` hoặc trên PowerShell bằng `$env:DINOMALY2_TEST_WEIGHTS='C:/weights/dinov2_vitb14_reg4_pretrain.pth'`. Sau đó chạy `python -m unittest discover -s tests -p test_frontier.py -k dinomaly2 -v`.
