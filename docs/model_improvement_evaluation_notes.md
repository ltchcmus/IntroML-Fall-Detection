# Model Improvement & Evaluation Notes

## 1. Mục tiêu

Tài liệu này ghi lại các hướng cải thiện model Fall Detection và các chỉ số cần đánh giá trước khi tích hợp vào ứng dụng.

Nội dung tập trung vào 2 phần:

- Cải thiện chất lượng model, đặc biệt là giảm bỏ sót Fall.
- Đánh giá tốc độ xử lý để xem hệ thống có phù hợp triển khai thực tế hay không.

---

## 2. Mục tiêu cải thiện model

Trong bài toán Fall Detection, lỗi quan trọng nhất cần giảm là **False Negative**.

False Negative nghĩa là:

```text
Thực tế: Fall
Model dự đoán: Non-fall
```

Lỗi này nguy hiểm hơn False Positive vì hệ thống có thể bỏ sót trường hợp té ngã thật.

Do đó, khi cải thiện model nên ưu tiên:

- Tăng Fall Recall.
- Giảm số lượng False Negative.
- Giữ False Positive ở mức chấp nhận được.
- Không chỉ tối ưu Accuracy.

---

## 3. Các hướng train lại sau khi evaluate

Sau khi evaluate model, cần phân tích các mẫu dự đoán sai rồi mới quyết định train lại.

Các hướng cải thiện đề xuất:

### 3.1. Điều chỉnh độ nhạy

Có thể hỗ trợ 3 mức độ nhạy:

```text
low / medium / high
```

Ý nghĩa:

- `low`: ít cảnh báo nhầm hơn, nhưng có thể bỏ sót một số trường hợp Fall khó.
- `medium`: mặc định, cân bằng giữa cảnh báo nhầm và bỏ sót.
- `high`: ưu tiên phát hiện Fall, giảm bỏ sót, nhưng có thể tăng cảnh báo nhầm.

Phía Python sẽ ánh xạ các mức này sang cấu hình cụ thể của model, ví dụ threshold hoặc rule xử lý kết quả.

---

### 3.2. Tune threshold trên validation set

Không nên cố định threshold mặc định nếu mục tiêu là tăng Fall Recall.

Cần thử nhiều threshold trên validation set và chọn mức phù hợp theo mục tiêu:

- Ưu tiên Recall nếu muốn giảm bỏ sót Fall.
- Ưu tiên Precision nếu muốn giảm cảnh báo nhầm.
- Có thể dùng F2-score nếu muốn ưu tiên Recall hơn Precision.

---

### 3.3. Hard example mining

Sau khi evaluate, cần lưu lại các mẫu khó:

- Fall bị dự đoán thành Non-fall.
- Non-fall bị dự đoán thành Fall.
- Các mẫu có xác suất gần ngưỡng quyết định.
- Các mẫu bị nhiễu skeleton, mất keypoint, occlusion hoặc chuyển động không rõ.

Sau đó có thể:

- Tăng tần suất xuất hiện của các mẫu khó khi train.
- Tạo augmentation nhẹ quanh các mẫu khó.
- Fine-tune model với learning rate nhỏ.

---

### 3.4. Cải thiện augmentation

Các hướng augmentation nên mô phỏng tình huống thực tế:

- Keypoint bị lệch nhẹ.
- Mất keypoint trong một số frame.
- Confidence score thấp.
- Occlusion một phần cơ thể.
- Thay đổi tốc độ chuyển động.
- Góc quay hoặc khoảng cách camera khác nhau.

Cần tránh augmentation quá mạnh làm biến dạng hành động, vì có thể khiến model học sai pattern.

---

### 3.5. Thử loss function phù hợp hơn

Có thể thử:

- Weighted Cross Entropy.
- Focal Loss.
- Tăng penalty cho lỗi False Negative.

Mục tiêu là giúp model tập trung hơn vào các mẫu Fall khó và giảm khả năng bỏ sót.

---

### 3.6. Cải thiện kiến trúc nếu cần

Nếu còn thời gian, có thể thử:

- Thêm temporal attention để model tập trung vào thời điểm xảy ra Fall.
- Với ST-GCN, thử adaptive graph hoặc learnable adjacency.
- Với TCN, thử giảm độ phức tạp để hạn chế overfitting.
- Với BiGRU, thử attention thay vì chỉ dùng hidden state cuối.

---

## 4. Đánh giá chất lượng model

Các chỉ số cần báo cáo:

```text
Accuracy
Precision
Recall
F1-score
Fall Recall
False Positive
False Negative
Confusion Matrix
```

Trong đó cần nhấn mạnh:

- **Fall Recall**: tỷ lệ phát hiện đúng các trường hợp Fall.
- **False Negative**: số trường hợp Fall bị bỏ sót.
- **False Positive**: số trường hợp Non-fall bị cảnh báo nhầm.

Với ứng dụng thực tế, Fall Recall và False Negative nên được ưu tiên hơn Accuracy.

---

## 5. Đánh giá tốc độ xử lý

Ngoài độ chính xác, cần đo tốc độ để xem hệ thống có thể chạy thực tế hay không.

Cần đo riêng từng phần:

| Thành phần | Chỉ số cần đo |
|---|---|
| Đọc video / stream | FPS input, độ trễ đọc frame |
| YOLO Pose Estimation | ms/frame, FPS |
| Preprocessing skeleton | ms/window |
| Fall Detection model | ms/window |
| Tổng pipeline | FPS end-to-end, latency tổng |
| Alert logic | thời gian từ lúc Fall đến lúc tạo cảnh báo |

Phần nặng nhất thường là **YOLO Pose Estimation**, không phải model Fall Detection phía sau.

---

## 6. Cấu hình evaluate speed đề xuất

Cần benchmark trên đúng phần cứng dự kiến deploy.

Các cấu hình nên thử:

```text
CPU only
```

Với mỗi cấu hình, ghi lại:

```text
average latency
min latency
max latency
FPS xử lý
CPU usage
RAM usage
```

---

## 7. Cấu hình xử lý video đề xuất ban đầu

Do dữ liệu train chủ yếu là video khoảng 5–6 giây, inference nên xử lý theo cửa sổ thời gian tương tự.

Cấu hình ban đầu:

```text
window_length = 6 giây
prediction_interval = 1–2 giây
overlap = có
```

Ví dụ:

```text
Window 1: 0–6s
Window 2: 2–8s
Window 3: 4–10s
```

Cách này giúp hạn chế trường hợp hành động té ngã nằm ngay ranh giới giữa hai đoạn xử lý.

---

## 8. Alert smoothing

Không nên chỉ dựa vào đúng một lần dự đoán nếu hệ thống chạy liên tục.

Có thể dùng rule đơn giản:

```text
Alert nếu:
- Một window có confidence rất cao
hoặc
- Nhiều window gần nhau cùng dự đoán Fall
```

Ví dụ:

```text
Nếu 2 trong 3 window gần nhất là Fall
→ tạo cảnh báo
```

Tuy nhiên, rule smoothing cần được kiểm tra trên validation/dev set để không làm giảm Fall Recall quá nhiều.

---

## 9. Kết quả cần có trước khi chốt model deploy

Trước khi chọn model deploy, cần có bảng tổng hợp:

| Model | Accuracy | Fall Recall | F1-score | False Negative | Speed | Ghi chú |
|---|---:|---:|---:|---:|---:|---|
| TCN | | | | | | |
| BiGRU | | | | | | |
| ST-GCN | | | | | | |

Model phù hợp deploy không nhất thiết là model có Accuracy cao nhất.

Cần cân bằng giữa:

- Fall Recall.
- False Negative.
- Tốc độ inference.
- Khả năng chạy trên phần cứng thực tế.
- Mức độ ổn định khi xử lý video liên tục.

---

## 10. Việc cần làm tiếp theo

Các việc cần ưu tiên:

- Evaluate lại model trên validation/test set.
- Thống kê False Negative và False Positive.
- Thử các mức độ nhạy `low / medium / high`.
- Benchmark tốc độ xử lý end-to-end.
- Đo riêng thời gian YOLO Pose Estimation.
- Kiểm tra khả năng chạy với video 6 giây và overlap 1–2 giây.
- Chọn model phù hợp nhất cho triển khai thử nghiệm.
