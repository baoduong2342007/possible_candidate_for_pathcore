# Nén bộ nhớ tham chiếu cho định vị lỗi công nghiệp

**Câu hỏi nghiên cứu.** Có thể giảm dung lượng memory bank đến mức nào mà vẫn duy trì khả năng định vị lỗi nhỏ trên nhóm sản phẩm chưa dùng để phát triển phương pháp?

Gói `study/` chạy ba pha trên MVTec AD và MVTec AD 2 public. Nó so sánh các mẫu ngân hàng dưới cùng trần byte thật, khóa cấu hình theo nhóm phát triển và xuất số liệu ghép cặp trên các nhóm giữ lại. `centroid+coreset/` chứa ứng viên gốc của repo và được gói nghiên cứu gọi trực tiếp. Trạng thái hiện tại là **code và giao thức đã chuẩn bị, benchmark thật đang chờ chạy**.

- [Thiết kế thí nghiệm, đối chứng, tiêu chí kết luận và hình cần báo cáo](docs/protocol.md)
- [Đối chiếu tài liệu gốc và vai trò từng paper](docs/evidence.md)

## Cài đặt trên máy chạy

Dùng Python 3.12 và chạy từ thư mục gốc repo. Ví dụ dưới đây dùng GPU NVIDIA với driver tương thích CUDA 12.6. Trên Windows dùng `.venv\Scripts\Activate.ps1` trong PowerShell. Có thể dùng chỉ mục wheel `cpu` và `--device cpu` cho kiểm tra nhẹ. Toàn bộ bài đo ưu tiên GPU vì ngân hàng FP32 quét lân cận chính xác.

```bash
git clone https://github.com/baoduong2342007/possible_candidate_for_pathcore.git
cd possible_candidate_for_pathcore
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r study/requirements.txt
python -m pip install -e './centroid+coreset'
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m unittest discover -s tests
```

Tải dữ liệu từ chủ sở hữu theo điều khoản cung cấp. Giải nén để `data/mvtec_ad/bottle/train/good/` tồn tại và với AD 2 là `data/mvtec_ad2/can/train/good/`. AD 1 dùng `test/{good,<defect>}` và `ground_truth/<defect>/*_mask.png`. AD 2 dùng `validation/good`, `test_public/{good,bad}` và `test_public/ground_truth/bad/*_mask.png`. CNN tải trọng số TorchVision IMAGENET1K_V1 ở lần đầu. DINOv2 tải checkpoint đã ghim revision khi chạy ablation. Dành dung lượng đĩa cho dữ liệu gốc, cache đặc trưng FP32 và các ngân hàng đã ghi. Có thể giữ riêng thư mục kết quả trên SSD khác bằng `--out`. [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) · [MVTec AD 2](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2) · [Wheel PyTorch](https://pytorch.org/get-started/previous-versions/)

## Chạy theo thứ tự

Dùng cùng đường dẫn `--out` trong một lượt nghiên cứu. `plan` chỉ in ma trận và có thể chạy ngay. `run` mặc định dùng toàn bộ nhóm và seed của pha. Để chia việc, giới hạn bằng `--category bottle` hay thêm `--seed 13`. Khi chia nhiều tiến trình, giao mỗi nhóm cho một tiến trình. Có thể chạy lại cùng lệnh sau khi bị ngắt. Kết quả đã có được đối chiếu với mã, dữ liệu và môi trường trước khi tiếp tục. Nếu hết VRAM, giảm `--batch-size` trước lượt chính thức. Giữ nguyên batch size và môi trường khi chạy tiếp cùng một nhóm.

```bash
python -m study plan --phase dev --suite core
python -m study run --phase dev --suite core --data data/mvtec_ad --device cuda
python -m study report --phase dev --suite core
python -m study lock

python -m study run --phase holdout --suite locked --data data/mvtec_ad --device cuda
python -m study report --phase holdout --suite locked

python -m study run --phase holdout --suite all --data data/mvtec_ad --device cuda
python -m study report --phase holdout --suite all

python -m study run --phase external --suite locked --data data/mvtec_ad2 --device cuda
python -m study report --phase external --suite locked
```

`core` phát triển 28 ứng viên và một tham chiếu FP32. `locked` kiểm tra các cấu hình đã chọn, tối đa bốn cấu hình và một tham chiếu. `all` bổ sung ablation và đường cong đối chứng, tổng cộng 49 cấu hình mỗi nhóm và seed. Kết quả từ `locked` được dùng lại ở `all`; báo cáo rộng hơn vẫn đánh giá tiêu chí chính chỉ trên lựa chọn trong `lock.json`. `external` chạy lựa chọn đã khóa trên AD 2 public. Có thể chạy `all` trên nhóm phát triển để khảo sát trước, nhưng bộ chọn triển khai luôn lấy ứng viên từ ma trận `core`.

## Kiểm chứng và nhận kết quả

```bash
python -m study verify --phase holdout --suite all
python -m study verify --phase external --suite locked
python -m study.qualitative --out results/bank-study --data data/mvtec_ad --phase holdout --category capsule --seed 13 --variant-a cnn__greedy__fp16__524288 --variant-b cnn__greedy__int4__524288
```

`verify` kiểm độ đầy đủ của ma trận, trần byte, SHA-256 của bank, bản ghi ngưỡng, nguồn và score grids. Cần giữ lại `lock.json`, bản ghi JSON từng lượt, bảng CSV, hình PNG và `decision.json`. Số đo cùng bank FP32 theo seed có thể được tái sử dụng. Đơn vị suy luận là **nhóm sản phẩm**. Đọc ngưỡng byte từ `results/bank-study/holdout/report/decision.json` và bằng chứng lặp lại từ thư mục báo cáo `external`. [Hướng dẫn đọc từng tệp](docs/protocol.md#đọc-kết-quả-và-vẽ-hình)

Thư mục dữ liệu và kết quả được bỏ qua bởi Git. Phần bàn giao công khai chứa mã và tài liệu. Hình ví dụ được tạo cục bộ từ ảnh benchmark và cần xử lý theo điều khoản của bộ dữ liệu trước khi công bố.
