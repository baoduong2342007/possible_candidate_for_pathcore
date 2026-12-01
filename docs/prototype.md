# Ứng viên e-means cho PatchCore

## Kết luận rà soát

Pipeline trong bản tổng hợp Gemini đáng thử. Câu hỏi phương pháp là **dưới cùng tổng số byte, gom patch rồi chọn coreset có giữ được định vị vùng lỗi nhỏ tốt hơn greedy trực tiếp không, và tần suất xuất hiện trên nhiều ảnh chuẩn có giúp bảo vệ chi tiết hiếm không?** Giữ câu hỏi về trần bộ nhớ thấp nhất của [giao thức gốc](protocol.md) làm đầu ra chính của nghiên cứu.

Ba điểm cần chỉnh trong bản đề xuất:

- **e-means tối ưu mục tiêu k-means.** Kết quả về loss/tốc độ gom cụm của Bessa và cộng sự hỗ trợ lựa chọn backend. Chất lượng heatmap và độ phủ lỗi nhỏ cần đo bằng thí nghiệm riêng. `Small Is Not Dead` còn chỉ ra rằng cụm nhỏ và cô lập có thể giữ thông tin giá trị. Bài đó sửa bước tái sinh cụm trong khi fit. Ứng viên ở đây dùng số ảnh đóng góp để giảm ưu tiên sau khi fit. [e-means v2](https://arxiv.org/abs/2611.09501v2) · [Mã FAISS](https://github.com/facebookresearch/faiss/blob/main/contrib/e_means/README.md) · [Small Is Not Dead](https://arxiv.org/abs/2611.18238)
- **Gom cụm và lọc patch đều có tiền lệ.** Saiku và cộng sự thay patch bằng tâm k-means. *Memory Pollution* giữ tâm k-means và thêm patch ở rìa theo mật độ. SoftPatch lọc nhiễu ở mức patch trước khi dựng coreset, còn TailedCore xử lý mâu thuẫn giữa lọc nhiễu và giữ mẫu đuôi trong bài toán tham chiếu nhiễm. Đóng góp có thể kiểm tra ở đây là quy tắc dựa trên số ảnh chuẩn độc lập trong coreset trên tâm cụm, dưới trần byte và nhóm sản phẩm giữ lại. Chưa xác lập tính mới hay lợi thế thực nghiệm. [Saiku và cộng sự](https://www.jstage.jst.go.jp/article/ieejjia/11/4/11_21013871/_article) · [Memory Pollution](https://www.mdpi.com/2504-4990/8/7/219) · [SoftPatch](https://papers.neurips.cc/paper_files/paper/2022/hash/637a456d89289769ac1ab29617ef7213-Abstract-Conference.html) · [TailedCore](https://openaccess.thecvf.com/content/CVPR2025/html/Jung_TailedCore_Few-Shot_Sampling_for_Unsupervised_Long-Tail_Noisy_Anomaly_Detection_CVPR_2025_paper.html)
- **Cần giữ lưới và phân biệt hai loại bộ nhớ.** Ảnh 224 × 224 cho lưới token 16 × 16 với ViT-S/14. Repo dùng ảnh 392 và lưới chung 28 × 28. Tái dùng fusion 384 chiều đã cân bằng hai nhánh để chi phí PCA vừa trần thấp. Ngân sách gồm cả mean, basis, header và scale INT8. Trọng số hai backbone và RAM/VRAM là các đại lượng triển khai riêng. AnomalyDINO là mốc cho DINOv2 patch 1-NN, còn Chen–Yu là tiền lệ so byte và độ ổn định quyết định cấp ảnh. [AnomalyDINO](https://arxiv.org/abs/2405.14529) · [Chen–Yu](https://arxiv.org/abs/2611.34134)

## Mô hình trong code

1. Tái dùng WideResNet50-2 và DINOv2 ViT-S/14 với backbone đóng băng. Mỗi biểu diễn đơn có 384 chiều. Fusion hiện tại ghép 192 chiều từ mỗi nhánh, sau khi căn về cùng lưới và chuẩn hóa từng nhánh.
2. Dùng tối đa 32.768 patch normal build theo seed làm pool chung cho các đối chứng PCA. Fit PCA không whitening về 64 chiều. Lưu mean FP32 và basis FP16; dùng đúng basis đã làm tròn để dựng bank và suy luận.
3. Từ số byte còn lại, xác định số hàng cuối `M`. Chạy FAISS e-means năm epoch với `K = min(4M, max(M, floor(N/2)))`, trong đó `N` là số patch trong pool. Gán lại patch vào tâm cuối cùng để đếm số patch và số **ảnh chuẩn khác nhau** của mỗi tâm.
4. Gắn cờ tâm có số patch không vượt phân vị 10%, khoảng cách đến tâm khác gần nhất vượt phân vị 90% và được tối đa một ảnh chuẩn hỗ trợ. Coreset farthest-first giảm trọng số của các tâm này xuống 0,5. Tâm có hỗ trợ từ ít nhất hai ảnh vẫn giữ trọng số 1. Đây là biến đại diện cho khả năng lặp lại. Nó có thể giữ nhiễu lặp lại hoặc giảm ưu tiên chi tiết chuẩn chỉ xuất hiện một lần.
5. Lưu bank INT8 đối xứng theo chiều và PCA trong hai tệp. Loader đọc lại cả hai trước khi chấm. Map dùng khoảng cách Euclid 1-NN và phép nội suy native hiện có của repo. Hệ số ưu tiên và bộ đếm cụm chỉ dùng lúc dựng bank.

PCA 384 → 64 chiếm đúng **50.704 byte** theo định dạng hiện tại. Tại 64 KiB, trần cho bank INT8 với đủ patch là **227 hàng** sau khi tính thêm header và scale. Các cột `bank_bytes`, `pca_bytes`, `artifact_bytes` và `n_vectors` cho phép kiểm tra riêng cả bốn đại lượng. Số hàng sau lượng tử là dung lượng có thể nạp, còn việc có thêm hàng cải thiện định vị hay không là câu hỏi thực nghiệm.

## Ma trận ablation

Dùng mốc **256 KiB** cho so sánh cơ chế. Đường cong dùng các trần **64, 128, 256 và 512 KiB**. Các cặp chính dùng cùng kích thước ảnh, cùng ngưỡng diện tích mask, cùng hard cap, cùng ảnh và seed. Trong họ PCA/INT8 dùng cùng pool dựng bank và cùng số hàng cuối khi đủ patch.

| Câu hỏi | Cặp hoặc nhóm cần đọc | Biến chính |
| --- | --- | --- |
| Gom cụm rồi chọn có hơn một tầng? | `pca_greedy`, `emeans_only`, `emeans_greedy` | Greedy trực tiếp trên patch PCA, e-means thẳng về M, hoặc e-means gom K rồi greedy về M |
| Cắt đuôi có hỗ trợ hay làm hại? | `emeans_greedy`, `emeans_hard`, `emeans_soft_count`, `emeans_soft` | Giữ nguyên K, PCA, INT8 và seed. So phạt mềm, cắt tối đa 1%, và điều kiện có thêm hỗ trợ qua ảnh |
| e-means có lợi riêng? | `lloyd_greedy` và `emeans_greedy` | Cùng tập đầu vào và K/M. So mặc định 25 phép lặp Lloyd với 5 epoch e-means, báo loss hoặc thời gian nếu muốn kết luận về solver |
| PCA nên đặt ở đâu? | `emeans_greedy` và `emeans_late` | Fit và lưu cùng PCA; thay không gian chạy clustering, greedy |
| Hai backbone có đáng dùng? | CNN, ViT và fusion với cùng `pca_greedy` hoặc `emeans_soft` | Cùng 64 chiều đầu ra và trần byte. Đọc điểm tuyệt đối và delta với full từng backbone |
| Mã hóa tốn ít byte có đáng? | FP16, INT8, INT4 với `emeans_soft` | Cùng trần byte. Số slot M và K có thể đổi. Muốn tách riêng nhiễu mã hóa, làm phép bổ sung trên chính cùng tập hàng |
| PCA có đáng trả chi phí cố định? | Greedy INT8 có PCA và greedy INT8 trên cùng biểu diễn gốc | Cùng trần tổng, cho cả hai dùng số hàng chúng thực sự chứa được. Raw greedy là pipeline gốc của repo |
| Ứng viên mới so với ứng viên cũ ra sao? | Fusion `emeans_soft` INT8 và CNN `supported_tail` FP16 của repo | Cùng trần tổng. Đây là so sánh hai pipeline vì biểu diễn, cách lọc và cách lưu đều khác |

Ứng viên chính cố định ở fusion + PCA + e-means + giảm trọng số theo số ảnh + INT8. Trên cả bốn trần, so với CNN greedy INT8, fusion PCA greedy INT8 và hai full FP32. `lock.json` lưu mã và ma trận dev. Các lựa chọn được cố định trước, tránh lấy kết quả holdout để đổi cách lọc hoặc ngưỡng. Nếu nghiên cứu sâu thêm, quét K/M và độ phân giải trên dev trong một lượt mới có khóa riêng. Để kết luận về *khử nhiễu*, dựng phép thử bổ sung với lóa sáng hoặc nhiễu cảm biến được chèn vào một phần normal build có vị trí biết trước, giữ nguyên calibration và test, rồi đo độ giữ tâm chuẩn hiếm và khả năng loại tâm nhiễu. Các bài đo chuẩn cho kết luận về chất lượng định vị và FPR trong điều kiện benchmark.

### Quy tắc đọc kết quả

- Chỉ số chính là small-PRO, với thành phần liên thông 8 hướng có diện tích tối đa 0,1% ảnh gốc, tại ngưỡng từ ảnh chuẩn nhắm FPR 1%. Chỉ số phụ là AU-PRO@0,05 theo kích thước (`small_aupro` cũng được kiểm biên −3 điểm phần trăm để chống trượt điểm vận hành), pixel AP, image AUROC, FPR test và chi phí bộ nhớ/tốc độ ([giải thích đầy đủ các độ đo](metrics.md)). Dùng các tham chiếu full, trần thấp nhất và biên 3 điểm phần trăm của [giao thức gốc](protocol.md).
- Kiểm định lợi ích phương pháp đã chốt là `fusion__emeans_soft__int8__262144` trừ `fusion__pca_greedy__int8__262144`. Dùng bootstrap ghép cặp theo nhóm sản phẩm sau khi trung bình qua seed. Cần ít nhất năm nhóm, cận dưới một phía 95% lớn hơn 0 cho small-PRO, cận dưới bảo thủ của delta small-AUPRO ít nhất −3 điểm phần trăm, FPR test tối đa 2% và tăng tối đa 1 điểm phần trăm so với đối chứng. Các cặp ablation còn lại là phân tích cơ chế có CI mô tả. Cần đi kèm kết quả từng nhóm khi diễn giải khoảng tin cậy từ mẫu nhóm nhỏ.
- Dùng `prototype_contrasts.csv` cho bảng so ghép cặp, `runs.csv` cho số tâm nhỏ/cô lập được giữ và tổng byte, `component_transitions.csv` cho các vùng phát hiện hoặc bỏ sót, và hai biểu đồ PRO/FPR có sẵn. Báo thời gian fit PCA, thời gian fit và gán cụm, và search từ đặc trưng cache. Phép so tốc độ triển khai một với hai backbone cần đo thêm batch 1 từ ảnh đầu vào đến heatmap trên cùng GPU. Thời gian search hiện có gồm PCA và 1-NN, encoder nằm ngoài phép đo.
- Suite giữ pha MVTec AD 1 dev/holdout và AD 2 public để kiểm tra ngoài tập, đồng thời đã hỗ trợ pha `--phase visa` (12 nhóm theo split chính thức `1cls.csv`) và `--phase ksdd2` (1 miền bề mặt, chỉ lấy ảnh chuẩn trong tập train làm `build` và `calibration`). Các kết quả ở VisA và KolektorSDD2 dùng cùng cấu hình đã khóa từ `dev` MVTec AD. [VisA và split của tác giả](https://github.com/amazon-science/spot-diff) · [KolektorSDD2](https://www.vicos.si/resources/kolektorsdd2/)

## Chạy prototype

Cài môi trường của [README](../README.md), rồi cài thêm FAISS. Phiên này dùng FAISS CPU cho cả Lloyd và e-means. `--device cuda` dùng GPU ở encoder và đường tìm 1-NN, và PCA query hiện chạy NumPy trên CPU. Có thể bắt đầu với một nhóm dev và seed 13 để kiểm tra thiết lập máy trước khi chạy hết ma trận. CLI dùng `results/bank-prototype` cho suite này.

```bash
python -m pip install faiss-cpu==1.16.0
python -m study plan --phase dev --suite prototype
python -m study run --phase dev --suite prototype --data data/mvtec_ad --device cuda
python -m study lock --suite prototype
python -m study run --phase holdout --suite prototype --data data/mvtec_ad --device cuda
python -m study report --phase holdout --suite prototype
python -m study run --phase external --suite prototype --data data/mvtec_ad2 --device cuda
python -m study report --phase external --suite prototype
python -m study verify --phase holdout --suite prototype
python -m study verify --phase external --suite prototype
```

Báo cáo holdout ghi quyết định về byte và phép kiểm ứng viên với PCA greedy trong `decision.json`. Phiên bàn giao chỉ kiểm thử với fixture tổng hợp. Kết quả MVTec cần chạy trên máy thí nghiệm.

## Tìm cấu hình theo từng ngân sách

Dùng `prototype-search` để tìm cấu hình phù hợp ở từng trần, dùng `prototype` để kiểm giả thuyết cố định ở PCA 64 + INT8. Phép tìm kiếm có bốn trần tổng **64, 128, 256 và 512 KiB**. 256 KiB là mốc quét rộng.

| Trục | Các cấu hình đưa vào ma trận dev |
| --- | --- |
| Số chiều và mã hóa ở 256 KiB | Không PCA, PCA 16/32/64/128 × FP32/FP16/INT8/INT4, với fusion. Mỗi cấu hình chạy greedy trực tiếp và e-means + coreset có hỗ trợ qua ảnh. |
| Ba mức byte còn lại | Không PCA, PCA 32 và 64 với FP16/INT8/INT4. PCA 16 và 128 với INT8 khi tổng tệp vừa trần. |
| Backbone (2^2 − 1) | Ở cả 4 mức 64, 128, 256 và 512 KiB, chạy đủ CNN, ViT và fusion ở PCA 32/64, INT8, với cùng hai lối chọn patch. |
| Gom cụm và chọn mẫu | Ở 256 KiB, thêm e-means trực tiếp, hai tầng thường, hard pruning, phạt theo số patch, Lloyd và PCA muộn. Ở 128 KiB, thử tỷ lệ K/M mục tiêu 2, 4 và 8 trên PCA 32/64 + INT8. Báo cả K/M thực tế khi pool giới hạn K. |

Ma trận lọc những cấu hình thiếu chỗ cho PCA, metadata và ít nhất một hàng. Ví dụ với đầu vào 384 chiều, PCA 128 lưu basis FP16 và mean FP32 đã chiếm **99.856 byte**, nên tự bị loại ở 64 KiB. Mỗi cặp trên cùng biểu diễn dùng chung pool chuẩn theo seed. Fitting e-means, PCA và threshold không dùng nhãn lỗi của nhóm giữ lại.

**Cách chọn.** Ở từng trần, xét các cấu hình có small-PRO trên ít nhất năm nhóm dev và macro FPR ảnh chuẩn test tối đa 2%. Ưu tiên cấu hình đạt các biên theo ước lượng điểm dev so với hai tham chiếu full, sau đó xếp theo small-PRO giảm dần, FPR tăng dần, tổng byte thực trung vị tăng dần, rồi ID. `lock.json` lưu bảng xếp hạng và khóa cấu hình dẫn đầu, greedy tốt nhất, pipeline gom cụm tốt nhất và greedy có cùng backbone, PCA, kiểu lưu với pipeline gom cụm đó. Một số vai trò có thể trùng cùng cấu hình. Holdout và AD 2 public chỉ chạy các cấu hình đã khóa và full FP32 tương ứng. Nếu một trần không có ứng viên đạt điều kiện dev thì trần đó không có lựa chọn. Đọc kết quả dưới dạng **tốt nhất trong ma trận đã thử ở mỗi trần**, với xác nhận chất lượng trên holdout.

`variants.csv` chứa toàn bộ điểm theo cấu hình. `search_shortlist.csv` đối chiếu các vai trò đã khóa với small-PRO, FPR và byte thực trong từng pha. `prototype_contrasts.csv` có delta ghép cặp so với greedy khớp cấu hình và các ablation. `decision.json` áp dụng tiêu chí duy trì độ phủ của nghiên cứu cho lựa chọn mỗi trần (kiểm cả với CNN full lẫn full cùng backbone), đồng thời ghi riêng đối chiếu `clustered` trừ `matched_greedy`. Mỗi cấu hình có ngưỡng riêng đã hiệu chuẩn trên ảnh chuẩn. Đồ thị dev hiển thị lát cắt fusion INT8 để bảng đầy đủ vẫn dễ đọc.

```bash
python -m study plan --phase dev --suite prototype-search
python -m study run --phase dev --suite prototype-search --data data/mvtec_ad --device cuda --category bottle --seed 13 --budget-kib 64
python -m study run --phase dev --suite prototype-search --data data/mvtec_ad --device cuda
python -m study lock --suite prototype-search
python -m study report --phase dev --suite prototype-search
python -m study run --phase holdout --suite prototype-search --data data/mvtec_ad --device cuda
python -m study report --phase holdout --suite prototype-search
python -m study run --phase external --suite prototype-search --data data/mvtec_ad2 --device cuda
python -m study report --phase external --suite prototype-search
```

Lượt một nhóm/một seed chỉ kiểm đường chạy. Có thể chia các lượt dev bằng `--budget-kib` và `--category`, nhưng `lock` yêu cầu đủ ma trận dev. Kết quả mặc định nằm trong `results/bank-prototype-search`.

### So đối thủ bên ngoài trên cùng ảnh và cách chấm

Đọc **overall, small, medium, large** cạnh nhau. Tách thành phần liên thông 8 hướng từ mask ở độ phân giải gốc. Mẫu số cho phân tầng là diện tích của toàn ảnh.

| Tầng | Quy tắc |
| --- | --- |
| Overall | Mọi thành phần lỗi |
| Small | Tối đa 0,1% diện tích ảnh |
| Medium | Trên 0,1% đến 1% diện tích ảnh |
| Large | Trên 1% diện tích ảnh |

Báo PRO tại ngưỡng hiệu chuẩn, AU-PRO@5%, số vùng ở mỗi tầng và FPR thật trên ảnh test chuẩn. Mỗi mô hình lấy ngưỡng riêng từ **cùng tập ảnh chuẩn calibration**, với FPR mục tiêu 1%. Dùng đúng ảnh test, mask và split cho mọi mô hình, rồi ghép cặp theo nhóm sản phẩm. Báo macro theo nhóm sau khi trung bình seed. Số nhóm góp vào từng tầng có thể khác vì có nhóm thiếu vùng thuộc tầng đó. Pixel AP và image AUROC bổ sung góc nhìn cấp pixel và cấp ảnh.

- **So dưới cùng trần bộ nhớ.** Chọn trước trần trên dev. Greedy khớp backbone, PCA, kiểu lưu và ảnh dựng bank là phép kiểm cơ chế của e-means. Với PatchCore-Lite, tính cả mã PQ, bảng mã, chỉ mục và cấu trúc theo sản phẩm cần lúc suy luận. Tổng byte ở mỗi nhóm phải vừa trần.
- **So chất lượng hệ thống.** Dùng cùng ảnh calibration, test và mask khi so SuperADD, ISVL++ hoặc RoBiS trên AD 2 public. Giữ nguyên preprocessing của từng hệ thống và ghi lại kích thước đầu vào, tiling, số ảnh chuẩn đã dùng, byte triển khai và chi phí suy luận. Lượt lấy từ checkpoint/bank cố định có một bản score map cho mỗi ảnh. Nếu dựng lại đối thủ theo seed, xuất một bản tương ứng mỗi seed.
- Chấm score map liên tục ở kích thước ảnh gốc. Dùng ngưỡng từ calibration chuẩn cho mọi hệ thống và khóa cấu hình trước khi dùng kết quả holdout. Điểm Seg-F1 public hoặc private trích từ bài báo được ghi với tên chỉ số và split của bài.

Sau khi có kết quả đã khóa của mình và xuất score map từ repo đối thủ, chạy:

```bash
python -m study.compare --suite prototype-search --phase external --budget-kib 256 --study-out results/bank-prototype-search --data data/mvtec_ad2 --maps exports/superadd --reference SuperADD --reference-mode fixed --out results/superadd-256
```

Đặt score map float ở đường dẫn tương ứng với ID ảnh. Ví dụ `can/validation/good/000.png` cần `exports/superadd/can/validation/good/000.npy`. Hỗ trợ NumPy và TIFF dấu phẩy động mà Pillow đọc được. Có thể xuất NumPy nếu TIFF nguồn dùng định dạng float16. Với `--reference-mode seeded`, thêm các thư mục `13`, `37`, `73` ngay dưới `--maps`. Code đối chiếu hash của bộ ảnh và mask với lượt nghiên cứu đã khóa, rồi xuất `paired_metrics.csv`, `paired_categories.csv`, `reference_runs.csv`, `component_transitions.csv` và `comparison.json`.

Đối chứng seed hoặc cùng byte cần `provenance.json` bản 2 do adapter tạo. Receipt gắn pha, suite, hash khóa, seed, ID ảnh theo vai trò, hash từng score map và từng artifact. Phép chấm cùng byte còn khớp trần và ID cấu hình ứng viên. Nếu chỉ có map tĩnh được xuất thủ công, dùng `--reference-mode fixed --comparison native`. Báo cáo đánh dấu nguồn là `unverified_import`.

Công cụ chấm nhận score map đã xuất. Các repo bên ngoài dựng mô hình và sinh map theo pipeline của tác giả.
