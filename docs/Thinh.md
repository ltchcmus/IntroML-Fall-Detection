## 1. Giao tiếp 3rd-party API
Thầy đọc file và nhờ AI để biết flow nha, bên cạnh thì
- Đọc file `backend/app/services/ai_client.py`. Hiện tại em đang để `USE_MOCK = True` để mô phỏng API
- Thầy cần đổi `USE_MOCK = False`, sau mở comment đoạn code để gọi API qua `requests.post` và điều chỉnh lại URL/Format nếu bên Đế có thay đổi.
- Gửi file `.mp4` chuẩn H.264 qua cho họ.
- **LƯU Ý**: Nói cho Đế biết chỉ cần nhận file `.mp4` và dùng `cv2.VideoCapture` để đọc trực tiếp định dạng H.264 mp4 

## 2. Real-time Feedback UI
- Sau khi nhận response (fall/non-fall, cùng với `person_id` và `timestamp` của lần dự đoán) từ 3rd-party API, Backend sẽ gửi trả về UI (hoặc UI sẽ poll thông qua `person_id`).
- Thầy cần update UI (trên app Expo):
  - Nhận và hiển thị cho đẹp trên UI như nào đó để oke tí
  - Kết quả dự đoán trả về phải kèm timestamp để UI biết đây là dự đoán của khung thời gian nào.
  - Em đã thêm tính năng bounding box ngay trên camera, thầy check lại việc match `person_id` từ kết quả trả về để đổi màu bounding box (ví dụ Đỏ là Ngã, Xanh là Bình thường) nếu cần.

## 3. Refine UI
- Làm đẹp giao diện (Animation, Layout, Colors) trên Expo.
- Thêm giao diện hiển thị Logs/History (từ DB SQLite mà em thiết lập).
- Gắn biến môi trường / UI setting cho mức độ nhạy (Sensitivity: low/medium/high). UI sẽ gửi kèm Sensitivity vào mỗi request.

# 4. Lệnh run 
## Backend
uvicorn app.main:app --host 0.0.0.0 --port 8000`
## Frontend
`npx expo start`


# Test thì lưu ý
tắt tường lửa nha
![alt text](image.png)
Thay bằng ip trên máy thầy nha
![alt text](image-1.png)