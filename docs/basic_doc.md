# Fall Detection Integration Notes

## 1. Mục tiêu

Tài liệu này ghi lại một số thống nhất ban đầu giữa phía Backend AI/Python service và Backend Web.

- **Backend AI / Python service**: xử lý phần Fall Detection.
- **Backend Web**: quản lý hệ thống, lưu dữ liệu, cung cấp API cho frontend.

Chi tiết kiến trúc tích hợp sẽ do hai phía thống nhất thêm trong quá trình làm.

---

## 2. Phía Python phụ trách

Phía Python sẽ phụ trách phần dự đoán Fall / Non-fall từ dữ liệu video.

Các phần chính:

- Load `model.pth`.
- Load `feature_scaler.pkl`.
- Nhận dữ liệu video từ phía backend theo cơ chế được thống nhất sau.
- Xử lý video, trích xuất skeleton/keypoints.
- Tiền xử lý dữ liệu đúng với pipeline lúc train.
- Chạy model Fall Detection.
- Trả kết quả dự đoán cho backend.

Hiện tại model được train chủ yếu trên các đoạn video khoảng **5-6 giây**, nên phía Python dự kiến xử lý theo cửa sổ thời gian khoảng **6 giây**.

Nếu xử lý liên tục, nên có overlap giữa các lần dự đoán. Ví dụ: mỗi lần xét đoạn gần nhất dài khoảng 6 giây, và dự đoán lại sau mỗi 1-2 giây. Cách này giúp giảm trường hợp hành động té ngã nằm ngay ranh giới giữa hai đoạn xử lý.

---

## 3. Dữ liệu đầu vào

Input chính của phía Python là **dữ liệu video**.

Cơ chế truyền video chưa cần cố định ở giai đoạn này. Backend có thể đề xuất cách phù hợp, ví dụ gửi file video, gửi đường dẫn video, stream, hoặc cơ chế khác.

Điều phía Python cần là nhận được dữ liệu video đủ dài để quan sát chuyển động và tạo input cho model.

Cấu hình xử lý dự kiến ban đầu:

- FPS xử lý: 30
- Độ dài cửa sổ video: 6 giây
- Khoảng thời gian giữa hai lần dự đoán: 2 giây

---

## 4. Cấu hình độ nhạy

Có thể hỗ trợ cấu hình độ nhạy phát hiện Fall để phù hợp với từng nhu cầu sử dụng.

Dự kiến có 3 mức:

```text
low / medium / high
```

Ý nghĩa:

- `low`: ít cảnh báo nhầm hơn, nhưng có thể bỏ sót một số trường hợp Fall khó.
- `medium`: mức mặc định, cân bằng giữa cảnh báo nhầm và bỏ sót.
- `high`: ưu tiên phát hiện Fall, giảm khả năng bỏ sót, nhưng có thể tăng cảnh báo nhầm.

Nếu backend không truyền cấu hình này, phía Python sẽ dùng mức mặc định là `medium`.

---

## 5. API Python dự kiến

### 5.1. Health check

```http
GET /health
```

Response ví dụ:

```json
{
  "status": "ok",
  "model_loaded": true,
  "scaler_loaded": true
}
```

---

### 5.2. Model info

```http
GET /model/info
```

Response ví dụ:

```json
{
  "model_name": "Fall Detection Model",
  "model_file": "model.pth",
  "scaler_file": "feature_scaler.pkl",
  "input_type": "video",
  "classes": ["non_fall", "fall"],
  "default_sensitivity": "medium",
  "supported_sensitivity": ["low", "medium", "high"]
}
```

---

### 5.3. Predict video

```http
POST /predict/video
```

API này dùng để gửi dữ liệu video sang Python và nhận kết quả dự đoán.

Input cụ thể sẽ thống nhất theo cơ chế tích hợp cuối cùng.

Optional parameters:

```json
{
  "sensitivity": "medium"
}
```

Response ví dụ:

```json
{
  "prediction": "fall",
  "fall_probability": 0.91,
  "fall_detected": true,
  "sensitivity_used": "medium"
}
```

Response khi không phát hiện té ngã:

```json
{
  "prediction": "non_fall",
  "fall_probability": 0.12,
  "fall_detected": false,
  "sensitivity_used": "medium"
}
```

---

## 6. Error format

Các API nên trả lỗi theo format thống nhất.

```json
{
  "error": true,
  "code": "INVALID_VIDEO",
  "message": "Cannot read input video."
}
```

---

## 7. Các điểm cần thống nhất thêm

- Cơ chế truyền video giữa backend và Python.
- Format response cuối cùng để frontend hiển thị.

