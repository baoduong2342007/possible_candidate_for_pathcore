# Giao thức nghiên cứu

## Câu hỏi và giả thuyết

**RQ chính.** Trong phát hiện bất thường công nghiệp, có thể giảm dung lượng bộ nhớ tham chiếu đến mức trần byte nào mà vẫn duy trì khả năng định vị lỗi nhỏ (`small_pro` và `small_aupro`) trên các **nhóm sản phẩm giữ lại** (các nhóm không tham gia pha phát triển/chọn cấu hình `dev`, chỉ dùng ảnh bình thường của từng nhóm để dựng bank và hiệu chuẩn ngưỡng theo đúng cấu hình đã khóa)?

1. Với một trần byte đã chốt, độ phủ của vùng lỗi nhỏ suy giảm bao nhiêu trên từng nhóm sản phẩm? Mức trần nhỏ nhất nào vượt tiêu chí giữ chất lượng?
2. Khi chia cùng ngân sách thành số hàng và số bit khác nhau, những vùng nào chuyển từ phát hiện sang bỏ sót? Có thể quy mức giảm cho sai số lượng tử hóa, độ phủ patch chuẩn, loại đặc trưng hay dịch chuyển ngưỡng đến đâu?

**Các giả thuyết cần chạy.** Giữ thêm patch bằng INT4 có thể chống thiếu độ phủ ở trần thấp, đồng thời lượng tử hóa mạnh có thể làm nhiễu điểm lân cận. Lợi thế ròng có thể đổi theo trần byte và nhóm sản phẩm. Ghép CNN–ViT có thể cải thiện chất lượng gốc hoặc độ bền sau nén. Hai khả năng được đo riêng với tham chiếu FP32 cùng backbone. Chọn phát biểu theo kết quả và khoảng tin cậy thu được.

## Tách nhóm và khóa phép thử

| Pha | Tập và nhóm sản phẩm | Vai trò |
| --- | --- | --- |
| Phát triển | MVTec AD. bottle, cable, carpet, grid, hazelnut, leather, metal_nut, pill | Chạy `prototype-search` cho RQ1 và `prototype` cho RQ2. Khóa từng suite. |
| Kiểm chứng chính | MVTec AD. capsule, screw, tile, toothbrush, transistor, wood, zipper | Kiểm tra chuyển sang nhóm mới trong cùng benchmark. |
| Kiểm chứng ngoài tập | MVTec AD 2 TEST_pub. can, fabric, fruit_jelly, rice, sheet_metal, vial, wallplugs, walnuts | Kiểm tra lặp lại trên tám nhóm mới với thay đổi dữ liệu và ánh sáng. |
| Kiểm chứng đa miền | VisA (`--phase visa`, 12 nhóm theo `1cls.csv`) & KolektorSDD2 (`--phase ksdd2`, 1 miền bề mặt) | Chống overfit họ MVTec trên sản phẩm đa vật thể/PCB và lỗi bề mặt; KSDD2 chỉ giữ ảnh chuẩn ở train và báo cáo riêng 1 miền. |

Trên AD 1, sắp xếp ảnh train chuẩn theo hash của ID. Dành xấp xỉ 20% cho hiệu chuẩn và toàn bộ phần còn lại (~80%) làm tập `build` chung. Trên AD 2, toàn bộ `train/good` là `build` và dùng `validation/good` để hiệu chuẩn. Seed 13, 37 và 73 điều khiển chọn dữ liệu bên trong bộ nén. Cách chia vai trò ảnh được giữ chung giữa các seed. Ứng viên centroid cũ tự tách nội bộ ~12,5% của `build` làm probe riêng (không được thêm ảnh chuẩn ngoài `build`) để chọn patch, và phép hiệu chuẩn dùng vai trò calibration. Script kiểm tra hash nội dung trùng qua vai trò và giữa tập chuẩn đã dùng với test.

RQ1 dùng `prototype-search` ở 64, 128, 256 và 512 KiB. RQ2 dùng suite `prototype` với cặp cố định ở 256 KiB. Suite CNN `core` có lưới bổ sung riêng gồm 32, 128, 512 và 2.048 KiB. Lựa chọn trên dev yêu cầu ít nhất năm nhóm có small-PRO và macro FPR ảnh chuẩn tối đa 2%. Ưu tiên cấu hình đáp ứng các biên small-PRO, small-AUPRO và mức tăng FPR theo ước lượng điểm dev so với CNN full và full cùng backbone. Trong cùng thứ hạng ưu tiên, chọn small-PRO cao nhất, sau đó FPR thấp nhất, rồi byte thực trung vị nếu dùng `prototype-search`, cuối cùng là ID cấu hình. Ghi `null` nếu không có ứng viên đủ điều kiện. `lock.json` cố định lựa chọn, nhóm, seed, hash mã và hash bản ghi dev. CLI kiểm khóa trước khi pha giữ lại duyệt ảnh test. Bảo toàn khóa và commit nguồn trước khi mở nhãn holdout. Việc đã xem hoặc dùng một nhóm giữ lại để chọn cấu hình trong quá khứ cần khai báo, vì điều đó giới hạn giá trị kiểm chứng độc lập của nhóm.

## Pipeline chung và cách tính byte

Ảnh RGB được resize toàn khung về 392 × 392. CNN dùng WideResNet-50-2 ImageNet, layer2 và layer3, trung bình lân cận 3 × 3 rồi căn về lưới 28 × 28 và gộp kênh cố định thành 384 chiều. ViT dùng token patch DINOv2 ViT-S/14 trên cùng lưới, 384 chiều. Fusion gộp cặp kênh mỗi nhánh thành 192 chiều, cân bằng chuẩn L2 giữa hai nhánh rồi nối thành 384 chiều. Đặc trưng đầu vào của ngân hàng được chuẩn hóa L2. Giữ cùng kích thước ảnh, lưới, phép nội suy bilinear về kích thước gốc và tọa độ mask. Điểm anomaly là khoảng cách Euclid đến vector gần nhất, quét chính xác trên bank tái tạo. Các lối `supported` thêm offset từng hàng trước khi tìm min. Đây là triển khai theo họ PatchCore với preprocessing, cách gộp kênh và điểm ảnh đã định sẵn. Khi chấm adapter PatchCore 1024D, ghi rõ điều kiện full-frame. Khi trích kết quả từ bài gốc, ghi pipeline và split của bài. [PatchCore gốc](https://github.com/amazon-research/patchcore-inspection) · [DINOv2](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056)

Tham chiếu FP32 giữ mọi patch trên các ảnh build theo từng backbone và nhóm. Random lấy mẫu hàng. Greedy dùng farthest-first trên không gian chiếu cố định theo seed và tối đa 32.768 ứng viên (đồng nhất với pool của nhánh prototype và PQ). Centroid tổng hợp prototype bằng phân đôi cụm trên cùng pool. INT8/INT4 dùng scale đối xứng FP32 theo kênh. Hai mã INT4 nằm trong một byte, có xử lý khi số chiều lẻ. Byte chi phí gồm header 32 byte, payload và scale nếu có. Với ứng viên gốc, dùng kích thước thật của toàn bộ tệp NPZ gồm offset và metadata. Mọi bản ghi dùng kích thước tệp đã lưu và kiểm được sau reload.

Số byte của bank là biến ngân sách. Trọng số backbone, cache đặc trưng thu thập offline, RAM/VRAM khi giải mã và ngưỡng vô hướng được hạch toán riêng. Giải mã tại suy luận có thể tạo các mảng FP32. Thời gian search đo batch 1 sau một lượt warm-up, gồm truy hồi từ đặc trưng cache đến điểm patch. Khi gọi `supported` dùng backend NumPy đang có trong ứng viên gốc. Bảng latency ghi backend. Để so tốc độ phương pháp, dùng cùng backend và điều kiện phần cứng, đồng thời đo nguồn lực encoder và toàn tuyến riêng.

## Đối chứng và ablation

| Câu trả lời muốn có | So sánh trong code | Biến được giữ chung |
| --- | --- | --- |
| Quy mô nén và chất lượng | CNN full FP32 với greedy FP32, FP16, INT8, INT4 trên bốn trần | Cùng build, backbone, lưới và phép đo. Trần byte giống nhau, ghi byte hiện thực của từng tệp. |
| Tác động chọn patch | Random FP16, greedy FP16, centroid FP16 và `supported_tail` FP16 tại cùng trần | Random và greedy cùng số hàng nếu ngân sách và đủ pool giống nhau. Centroid tạo hàng tổng hợp. Với ứng viên gốc, offset và định dạng NPZ được tính vào trần. |
| Tác động lượng tử | Cùng 128 hàng greedy lưu FP32, FP16, INT8, INT4 và cùng full giữ mọi hàng | Tập hàng cố định trong mỗi phép so. Chênh lệch byte ở đây là tác động của cách mã hóa. |
| Tác động backbone | CNN, ViT, fusion full FP32. So lại ba pipeline dưới greedy FP16 và từng trần. | Cùng lưới, số chiều, trần byte, ảnh chuẩn và chấm điểm. Báo cả điểm tuyệt đối và delta với full cùng backbone. Khác biệt giữa các backbone có thể gồm cả dữ liệu tiền huấn luyện và biểu diễn. |
| Tác động của offset và trọng số đuôi | 512 KiB gồm `anchor_greedy`, `supported`, `supported_tail`, `supported_tail_raw` | `supported_tail` và `supported_tail_raw` giữ nguyên hàng và ngân sách, thay giá trị offset bằng 0. `supported` và `supported_tail` cùng dạng offset, khác cách đặt trọng số probe. |
| Dịch điểm và trường hợp bỏ sót | Small-PRO với ngưỡng riêng và với ngưỡng của full cùng backbone. Ghép component giữa FP16 và INT4 cùng ngân sách. | Cùng ảnh test và chính xác cùng mask. Theo dõi sai số điểm patch trên ảnh chuẩn calibration như dấu hiệu cơ chế; dùng dữ liệu lỗi để kiểm tra chất lượng đích. |

**Mốc văn liệu.** PatchCore gốc là baseline thuật toán. Chen–Yu là đối chiếu gần nhất cho byte và lượng tử vô hướng. Matrix ở đây chạy trực tiếp họ scalar INT8 cùng trần và cung cấp kết quả định vị mới sau khi có số liệu. Thực nghiệm PQ của bài và PatchCore-Lite có thêm bảng mã và đường truy hồi riêng; số công bố và thử nghiệm tiếp theo cần trình bày theo điều kiện đó. Saiku và nghiên cứu *Memory Pollution* đặt đường so cho prototype và centroid cộng patch rìa. Với mốc mạnh ngoài họ nén, dùng EfficientAD và INP-Former trên cùng giao thức nếu tái chạy. SuperADD cung cấp mốc AD 2 mới hơn. Các mốc văn liệu này nằm ngoài ma trận chạy tự động. Khi thêm một mốc, dùng split public, cấu hình dựng từ nhóm dev, cùng ngưỡng hiệu chuẩn, cùng ảnh và code metrics của nghiên cứu. Với pipeline không có bank, báo chất lượng và chi phí toàn hệ thống trong bảng riêng. [Phân tích và nguồn của từng paper](evidence.md)

## Hiệu chuẩn, chỉ số và quy tắc kết luận

- **Chỉ số chính** là small-PRO tại ngưỡng có FPR mục tiêu 1% trên ảnh calibration chuẩn. Dùng thành phần liên thông 8 hướng của mask gốc. Vùng nhỏ có diện tích tối đa 0,1% ảnh gốc. PRO là trung bình đều theo vùng của tỷ lệ pixel trong vùng vượt ngưỡng. Vùng vừa có diện tích trên 0,1% đến 1%, vùng lớn trên 1%. Quy ước 0,1% được chọn trước khi đọc kết quả.
- Mỗi bank nhận ngưỡng riêng từ thống kê thứ tự chính xác trên toàn bộ pixel float32 của calibration. Phép so sánh `score > threshold` bảo đảm FPR calibration không vượt 1% và có thể thấp hơn khi nhiều điểm trùng ngưỡng. Báo `calibration_fpr` thực đạt. Báo FPR thực trên ảnh **test chuẩn**. FPR khi tính AUPRO dùng tất cả pixel nền, gồm cả nền của ảnh lỗi.
- Chỉ số phụ gồm `AU-PRO@0,05` tổng thể và theo kích thước, pixel AUROC/AP, image AUROC/AP, cùng tốc độ truy hồi. Image score lấy max của map đã nội suy. AUPRO và pixel ranking dùng histogram 65.536 bin float32 có thứ tự. Kết quả chính tại ngưỡng sử dụng điểm đầy đủ; histogram của chỉ số phụ và độ phân giải 392 cần được nêu rõ khi đối chiếu số MVTec AD 2.
- Tính delta ứng viên trừ full FP32 theo cặp cùng nhóm và seed. Trung bình qua seed trong nhóm, rồi macro bằng trọng số đều giữa nhóm. Dùng bootstrap ghép cặp 50.000 mẫu ở cấp nhóm. Các nhóm thiếu vùng nhỏ có chỉ số small-PRO trống và vẫn góp vào chỉ số có dữ liệu. Cỡ mẫu nhóm nhỏ làm khoảng tin cậy nhạy với từng sản phẩm. Báo bảng từng nhóm cùng khoảng và số nhóm thực sự được chấm.
- Ứng viên đã khóa đạt ở một trần khi có ít nhất năm nhóm với small-PRO theo cặp và năm nhóm với FPR theo cặp, macro FP32 small-PRO ít nhất 20%, cận dưới một phía đã hiệu chỉnh Bonferroni của delta ít nhất −3 điểm phần trăm **cho cả `small_pro` lẫn `small_aupro` không phụ thuộc ngưỡng**, FPR macro test tối đa 2% và tăng tối đa 1 điểm phần trăm so với full. Khi ứng viên dùng backbone khác CNN (như `vit` hoặc `fusion`), các điều kiện giữ chất lượng và tăng FPR phải đạt đồng thời cả với **full FP32 cùng backbone** lẫn **CNN full FP32** để tránh việc đổi backbone hoặc dịch ngưỡng FPR che lấp suy giảm do nén. Cận dùng phân vị 0,05/4 của bootstrap. Với small-AUPRO, tính delta bảo thủ từ cận dưới histogram của ứng viên trừ cận trên của full trên từng cặp. Nếu điểm ước lượng qua mọi gate nhưng delta bảo thủ không qua, ghi `aupro_resolution_limited`. Các ngưỡng 20%, −3 điểm và 2% là giả định thiết kế cần chốt và ghi trước khi chạy. Giá trị báo cáo chính là **trần thấp nhất trong lưới đã thử đạt toàn bộ điều kiện**, kèm byte hiện thực và tỷ lệ với full. Nếu chưa đủ, báo không có trần được xác nhận, ghi lý do từng trần và giữ các ước lượng mô tả. Chấm AD 2 public theo cùng lựa chọn và tiêu chí, độc lập với quyết định chính. Xem chi tiết công thức và phạm vi từng chỉ số tại [tài liệu độ đo](metrics.md).

## Đọc kết quả và vẽ hình

| Đầu ra | Nội dung cần báo |
| --- | --- |
| `decision.json` và `report.md` | Quy tắc, điều kiện từng trần, cận dưới hiệu chỉnh, số nhóm theo cặp và trần chính đạt. Ghi kết quả external riêng. |
| `runs.csv` và `variants.csv` | Byte thực, trần, phần byte so với full, số hàng, backbone, thời gian search median/p95, FPR, small-PRO, AUPRO nhỏ và tổng thể. Dùng số lượng component trong một seed để đếm số vùng riêng biệt. |
| `small_pro_by_budget.png` và `normal_fpr_by_budget.png` | Đường delta small-PRO theo trần byte ở trục log và đường FPR test. Điểm hình thoi chỉ cấu hình đã khóa. Hình small-PRO dùng CI 95% mô tả và đường −3 điểm phần trăm. Đọc giá trị byte thực từ CSV. |
| `paired_metrics.csv` và `paired_categories.csv` | Vẽ forest plot delta theo nhóm ở trần đã chốt và bar chart ablation với `rows128`, backbone và offset. |
| `component_transitions.csv` | Bảng 2 × 2 theo kích thước. Một vùng được tính là phát hiện trong bảng này khi recall của vùng ít nhất 50%. Báo tổng số bị mất/phát hiện mới giữa hai kiểu nén cùng trần. |
| `study.qualitative` | Ảnh, mask native, heatmap full và hai ứng viên, viền vùng trên ngưỡng và recall. Lấy ca chênh lệch cao nhất mỗi chiều, ca cả hai phát hiện nếu có và một ảnh chuẩn với quy tắc ID cố định. |

Kiểm byte và hash bằng `verify`, kiểm ranh giới normal-only trong bản ghi `*.normal.json`, đối chiếu tên nhóm và số lượng mask/ảnh với dữ liệu gốc. Lặp lại một nhóm và ba seed ở một output mới để kiểm tái lập byte, bank hash, ID vùng và điểm trong sai số số học đã ghi. Nếu CUDA và CPU cho sai số quanh ngưỡng, dùng cùng backend trong so sánh chính và ghi kiểm độ nhạy riêng. Không cộng các bản ghi cùng mặt nạ qua ba seed thành số lỗi khác nhau.

Giới hạn diễn giải gồm lưới bộ nhớ rời rạc, sai số đại diện từ một kích thước ảnh, ít nhóm sản phẩm, public test AD 2 và tiền huấn luyện khác nhau giữa CNN và ViT. Thí nghiệm độ phân giải cao hơn, PQ đầy đủ, hiệu chuẩn lặp lại kiểu Chen–Yu và tái chạy EfficientAD trên cùng split có thể mở rộng kiểm chứng sau khi có kết quả theo giao thức này.

Phần bàn giao áp dụng các bước nghiên cứu nguồn, thiết kế, xây mã và rà soát tái lập của academic-research-suite. Ba subagent Sol 6.2 Medium nhận context riêng cho tài liệu, bộ nén và chấm điểm. Phần tích hợp được kiểm bằng fixture tổng hợp CPU. Giao thức v2 có thêm kiểm tra hồi quy trên fixture tổng hợp cho calibration, cận sai số histogram, dữ liệu KolektorSDD2, resume và provenance. Các kết quả thực nghiệm và phần viết kết luận chờ benchmark thật.
