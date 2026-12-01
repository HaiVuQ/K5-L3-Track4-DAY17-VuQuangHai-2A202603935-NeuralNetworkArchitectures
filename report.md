# Báo cáo Day 17 · Neural Network Architectures

- **Dữ liệu huấn luyện (`n_train`):** 55,000 ảnh MNIST (`epochs = 2`) cho mọi lượt phân loại.
- **Môi trường chạy:** CPU local (`device = cpu`, `torch = 2.14.1+cpu`).

---

## 1. MLP và CNN

| Model | Config | Tham số | `val_acc` qua 3 seed | `val_shift4` qua 3 seed | `test_acc` qua 3 seed | `p95_ms` (median) | `train_s` (mean) |
|---|---|---:|---:|---:|---:|---:|---:|
| `raw_mlp` | `default` | 50,890 | 95.23 ± 0.41% | 27.96 ± 1.01% | 95.83 ± 0.34% | 0.315 | 11.8 |
| `cnn` | `w8-flatten` | 9,098 | 98.10 ± 0.18% | 60.27 ± 1.47% | 98.45 ± 0.10% | 4.380 | 141.6 |

**Vai trò của việc dùng chung kernel (weight sharing):**
- `cnn w8-flatten` chỉ có **9,098 tham số** (ít hơn `raw_mlp` **5.59 lần** so với 50,890 tham số) nhưng đạt `val_acc` cao hơn **+2.87 điểm phần trăm** (98.10% so với 95.23%) và ổn định hơn qua các seed (độ lệch chuẩn 0.18% so với 0.41%).
- Trong `raw_mlp`, mỗi pixel trong 784 đầu vào có trọng số riêng cho từng nơ-ron ẩn nên một nét thẳng hay góc cong ở vị trí khác nhau phải được học lại từ đầu, dẫn đến nhiều tham số nhưng khái quát hóa không gian kém (khi dịch ảnh 4 pixel, `val_shift4` tụt xuống 27.96%).
- Ngược lại, lớp tích chập 3×3 (`conv2d` bằng `F.unfold` + nhân ma trận) áp dụng **cùng một bộ kernel** lên mọi ô 3×3 của ảnh. Nhờ dùng chung trọng số và kết hợp `MaxPool2d`, CNN trích xuất được đặc trưng cục bộ (cạnh, nét cong) bất kể vị trí xuất hiện, vừa giảm mạnh số tham số vừa cải thiện rõ rệt cả độ chính xác ảnh gốc lẫn khả năng chịu dịch (`val_shift4` đạt 60.27%).

---

## 2. Xáo pixel ở seed 0 (`--permute`)

| Model | Config | `val_acc` ảnh gốc | `val_acc` ảnh xáo | Chênh lệch (điểm phần trăm) | `test_acc` ảnh gốc → xáo |
|---|---|---:|---:|---:|---:|
| `raw_mlp` | `default` | 94.82% (0.9482) | 95.28% (0.9528) | +0.46 | 95.52% → 95.86% |
| `cnn` | `w8-flatten` | 98.24% (0.9824) | 94.54% (0.9454) | -3.70 | 98.40% → 94.89% |

**Giải thích ảnh hưởng của vị trí tương đối giữa các pixel:**
- Với `raw_mlp`, lớp đầu tiên kết nối đầy đủ (fully connected) mọi pixel tới 64 nơ-ron ẩn và không giả định bất kỳ cấu trúc không gian 2D nào. Việc xáo cố định thứ tự 784 pixel chỉ tương đương với việc hoán vị các hàng của ma trận trọng số `W1`, nên độ chính xác hầu như không bị ảnh hưởng (chênh lệch +0.46 đpt nằm trong dao động ngẫu nhiên giữa các lần khởi tạo/thứ tự batch).
- Với `cnn`, phép tích chập 3×3 dựa chặt vào **thiên kiến quy nạp về tính cục bộ 2D (spatial locality)** — giả định rằng các pixel cạnh nhau tạo thành nét vẽ có nghĩa. Khi xáo pixel, các pixel lân cận không còn thuộc cùng một nét chữ, khiến kernel 3×3 mất lợi thế trích xuất đặc trưng không gian và `val_acc` giảm mạnh **-3.70 điểm phần trăm** (từ 98.24% xuống 94.54%, thấp hơn cả `raw_mlp` trên ảnh xáo).

---

## 3. Thử nghiệm cải tiến ở seed 0

Tiêu chí chọn ở Bước 3 theo tập `val` so với CNN gốc ở seed 0 (`val_acc = 98.24%`, `val_shift4 = 61.28%`): giữ các cấu hình có `val_acc` giảm tối đa **0.5 điểm phần trăm** (ngưỡng **≥ 97.74%**), rồi chọn cấu hình có `val_shift4` cao nhất.

| Model | Config | `val_acc` | `val_shift4` | Đạt ngưỡng `val_acc ≥ 97.74%` | `params` | `p95_ms` | `train_s` |
|---|---|---:|---:|:---:|---:|---:|---:|
| `cnn` (gốc) | `w8-flatten` | 98.24% (0.9824) | 61.28% (0.6128) | Mốc | 9,098 | 4.380 | 142.7 |
| `cnn` (`--augment 2`) | `w8-flatten-aug2` | 97.98% (0.9798) | **90.84% (0.9084)** | Đạt (-0.26 đpt) | 9,098 | 6.397 | 160.1 |
| `cnn` (`--bn`) | `w8-flatten-bn` | 98.16% (0.9816) | 63.74% (0.6374) | Đạt (-0.08 đpt) | 9,146 | 3.259 | 180.8 |
| `lstm` (kiến trúc khác) | `default` | 96.42% (0.9642) | 52.12% (0.5212) | Không (-1.82 đpt) | 24,714 | 4.314 | 89.1 |

**So sánh kiến trúc khác (`lstm`) với CNN gốc và sự đánh đổi:**
- `lstm` đọc ảnh như chuỗi 28 hàng (mỗi bước 28 pixel) và phân loại ở hàng cuối cùng. Nhờ sử dụng kernel tối ưu sẵn của PyTorch (`nn.LSTM`) thay vì `conv2d` tự viết bằng `F.unfold`, `lstm` huấn luyện nhanh hơn CNN gốc trên CPU (`89.1 s` so với `142.7 s`) và có độ trễ suy luận tương đương (`p95_ms = 4.314 ms` so với `4.380 ms`).
- Tuy nhiên, sự đánh đổi là `lstm` cần số tham số nhiều hơn **2.72 lần** (`24,714` so với `9,098`) nhưng cả `val_acc` (`96.42%`, thấp hơn 1.82 đpt) lẫn `val_shift4` (`52.12%`, thấp hơn 9.16 đpt) đều kém hơn CNN gốc. Nguyên nhân là `lstm` chỉ có tính chia sẻ trọng số theo trục dọc (qua 28 bước thời gian), còn trong mỗi hàng 28 pixel nó vẫn chiếu tuyến tính dày đặc nên rất nhạy với việc dịch ngang 4 pixel.
- Trong hai thay đổi trên CNN, `--bn` tăng nhẹ `val_shift4` (+2.46 đpt) nhưng làm thời gian train tăng lên `180.8 s`; trong khi `--augment 2` (`random_shift`) giúp `val_shift4` tăng vọt **+29.56 đpt** (từ 61.28% lên 90.84%) mà không tăng thêm tham số (`9,098`) và chỉ giảm `val_acc` 0.26 đpt (nằm trong ngưỡng cho phép).

---

## 4. Cấu hình đề xuất

- **Model & Config chọn:** `cnn` với cấu hình **`w8-flatten-aug2`** (`--model cnn --augment 2`).
- **Lý do chọn (theo tập `val` ở seed 0):** Trong các cấu hình đạt ngưỡng `val_acc ≥ 97.74%`, `cnn w8-flatten-aug2` có `val_acc = 97.98%` (chỉ giảm 0.26 đpt so với CNN gốc) và đạt `val_shift4 = 90.84%` — cao nhất trong toàn bộ các cấu hình thử nghiệm, vượt trội so với `w8-flatten-bn` (63.74%) và `w8-flatten` gốc (61.28%).

**Đối chiếu qua 3 seed (0, 1, 2) giữa CNN gốc và cấu hình đề xuất:**

| Model & Config | `params` | `val_acc` | `val_shift4` | `test_acc` | `shift2_acc` (test) | `shift4_acc` (test) | `p95_ms` (median) | `train_s` (mean) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cnn w8-flatten` (gốc) | 9,098 | 98.10 ± 0.18% | 60.27 ± 1.47% | 98.45 ± 0.10% | 95.26 ± 0.70% | 62.65 ± 1.48% | 4.380 | 141.6 |
| **`cnn w8-flatten-aug2` (chọn)** | **9,098** | **97.91 ± 0.07%** | **90.07 ± 0.68%** | **98.51 ± 0.05%** | **97.73 ± 0.09%** | **91.06 ± 0.53%** | **3.193** | **165.5** |

- Qua 3 seed, mức cải thiện trên ảnh dịch 4 pixel là cực kỳ có ý nghĩa thống kê: `val_shift4` tăng **+29.80 điểm phần trăm** (từ `60.27 ± 1.47%` lên `90.07 ± 0.68%`), `shift4_acc` trên tập test tăng **+28.41 điểm phần trăm** (từ `62.65 ± 1.48%` lên `91.06 ± 0.53%`), và `test_acc` ảnh gốc thậm chí còn nhỉnh hơn nhẹ (`98.51 ± 0.05%` so với `98.45 ± 0.10%`).
- Chi phí phải trả rất nhỏ: không tăng số tham số (`9,098`), không tăng chi phí suy luận khi triển khai (vì augmentation chỉ chạy lúc train), chỉ tăng thời gian huấn luyện trung bình thêm ~23.9 giây (+16.9%).

**Rủi ro khi dùng cấu hình này ngoài thực tế:**
- Mô hình chỉ được tăng cường dữ liệu bằng dịch tịnh tiến nhỏ trong phạm vi `±2` pixel (`random_shift`) và dùng đầu phân loại `flatten` (vẫn giữ thông tin vị trí tuyệt đối trên lưới 7×7). Khi triển khai thực tế với ảnh chụp chữ số bị **dịch lệch mạnh hơn** (ví dụ > 4–6 pixel sát mép ảnh), **xoay nghiêng, phóng to/thu nhỏ, nhiễu nền hoặc thay đổi độ tương phản/ánh sáng** (không giống nền đen chuẩn hóa của MNIST), độ chính xác có thể giảm mạnh. Do đó cần bổ sung tiền xử lý căn giữa/chuẩn hóa và mở rộng các phép augmentation (xoay, co giãn, nhiễu) cũng như giám sát phân phối dữ liệu đầu vào (data drift) trong vận hành.

---

## 5. Bonus · Diffusion (`TinyUNet` trên MNIST)

Đã hoàn thành TODO-A (`attention` trong `tinyarch/attention.py`), TODO-D1 (`q_sample`) và TODO-D2 (`diffusion_loss` trong `tinyarch/diffusion.py`), qua toàn bộ test trong `tests/test_extra.py`. Huấn luyện `TinyUNet` (349,633 tham số) trên CPU với `epochs = 3`, `n_train = 20,000`, `T = 200`, `seed = 0` (`train_s = 3110.2 s`, loss giảm từ `0.2101` → `0.0542` → `0.0445`) và sinh 64 ảnh bằng `ddim_eta1` tại 200, 20 và 5 lần gọi mạng (`diffusion.csv`):

| Số lần gọi mạng (`network_calls`) | Thời gian sinh 64 ảnh (`seconds_for_64`) | Thời gian mỗi lần gọi (`ms_per_call`) | Ảnh mẫu | Nhận xét chất lượng ảnh |
|---:|---:|---:|---|---|
| **200** | 165.99 s | 830.0 ms | `samples_200.png` | Nét vẽ sắc, nền đen sạch, tách biệt rõ ràng giữa nét sáng và nền; tuy nhiên tốn thời gian sinh lâu nhất. |
| **20** | 16.99 s | 849.3 ms | `samples_20.png` | Nhanh hơn **9.8 lần** so với 200 bước; nét vẽ vẫn giữ độ sắc tương đương 200 bước với nền sạch, chỉ có một vài chi tiết mép nét hơi thô hơn nhẹ. |
| **5** | 5.42 s | 1084.7 ms | `samples_5.png` | Nhanh hơn **30.6 lần** so với 200 bước, nhưng do bước nhảy khử nhiễu quá lớn nên ảnh bị nhòe/mờ, còn quầng nhiễu quanh nét và cấu trúc nét kém rõ ràng hơn hẳn. |

**Kết luận về đánh đổi số bước lấy mẫu:** Thời gian sinh ảnh tỉ lệ gần tuyến tính với số lần gọi mạng (`seconds_for_64 ≈ network_calls × ms_per_call`, với mỗi lần gọi `TinyUNet` trên batch 64 mất khoảng 0.83–1.08 giây trên CPU). Với cùng một mạng `TinyUNet` đã huấn luyện, giảm từ 200 xuống **20 lần gọi** rút ngắn thời gian sinh gần 10 lần mà chất lượng thị giác vẫn gần tương đương, trong khi giảm tiếp xuống **5 lần gọi** làm chất lượng khử nhiễu suy giảm rõ rệt.

