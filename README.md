# Fall Detection System

Hệ thống phát hiện té ngã (Fall Detection) ứng dụng Deep Learning, bao gồm xử lý thời gian thực qua luồng video từ camera điện thoại. Kiến trúc hệ thống được chia làm 3 thành phần chính hoạt động theo mô hình Microservice.

## Cấu trúc Dự án

- `ai-service/`: Chịu trách nhiệm phân tích video, trích xuất khung xương (YOLOv8n-pose & ByteTrack) và suy luận phát hiện té ngã bằng mô hình học máy (BiGRU/TCN). Chạy tại port `8001`.
- `backend/`: Đóng vai trò là cầu nối, tiếp nhận luồng video (frames) từ điện thoại qua WebSocket, đóng gói thành segment, gửi sang AI Service, lưu trữ lịch sử (SQLite) và trả kết quả. Chạy tại port `8000`.
- `ui/`: Ứng dụng di động (React Native / Expo) quay video trực tiếp và hiển thị cảnh báo đỏ rực trên màn hình khi phát hiện người bị ngã.
- `docs/`: Tài liệu tham khảo, báo cáo, file LaTeX.

---

## Hướng dẫn Cài đặt & Khởi chạy

Bạn có thể chạy dự án bằng **Docker Compose** (Khuyên dùng) hoặc **Chạy thủ công bằng Virtual Environment (venv)**.

### Cách 1: Chạy bằng Docker Compose (Khuyên dùng)

Cách này sẽ tự động thiết lập toàn bộ môi trường và tự động kết nối Backend Web với AI Service. Bạn cần cài đặt sẵn [Docker Desktop](https://www.docker.com/products/docker-desktop/).

1. Mở terminal tại thư mục gốc của dự án (`Final-ML`).
2. Chạy lệnh:
   ```bash
   docker-compose up -d --build
   ```
3. Sau khi quá trình build hoàn tất, hai dịch vụ sẽ tự động chạy:
   - Backend Web: `http://localhost:8000`
   - AI Service: `http://localhost:8001`
4. Để xem log lỗi hoặc quá trình nhận diện:
   ```bash
   docker-compose logs -f
   ```
5. Để tắt hệ thống:
   ```bash
   docker-compose down
   ```

### Cách 2: Chạy thủ công bằng VENV (Dành cho Dev)

Nếu bạn muốn tùy chỉnh code Python, bạn cần khởi chạy từng dịch vụ riêng biệt. Yêu cầu hệ thống cài sẵn **Python 3.10+**.

#### Khởi chạy AI Service (Cổng 8001)

1. Mở một cửa sổ Terminal mới và trỏ vào thư mục `ai-service`:
   ```bash
   cd ai-service
   ```
2. Tạo và kích hoạt môi trường ảo (venv):
   ```bash
   python -m venv .venv
   # Với Windows:
   .\.venv\Scripts\Activate.ps1
   # Với macOS/Linux:
   # source .venv/bin/activate
   ```
3. Cài đặt các thư viện cần thiết:
   ```bash
   pip install -e ".[dev]"
   ```
4. Copy file cấu hình `.env`:
   ```bash
   # Windows:
   copy .env.example .env
   # macOS/Linux: cp .env.example .env
   ```
5. Khởi chạy Server:
   ```bash
   uvicorn fall_detection_ai.main:app --host 0.0.0.0 --port 8001 --reload
   ```

#### Khởi chạy Backend Web (Cổng 8000)

1. Mở một cửa sổ Terminal thứ hai và trỏ vào thư mục `backend`:
   ```bash
   cd backend
   ```
2. Tạo và kích hoạt môi trường ảo (venv):
   ```bash
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. Cài đặt các thư viện cần thiết:
   ```bash
   pip install -r requirements.txt
   ```
4. Khởi chạy Server:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```

---

## Hướng dẫn thêm file model cho AI Service

1. Truy cập link Google Drive: [BigRU Model](https://drive.google.com/drive/folders/158QR19vCbM0YDcaJwY8gZKwNL1sf1HlO)
2. Download 2 file `best_model.pth` và `feature_scaler.pkl`
3. Copy 2 file trên vào thư mục `ai-service/models/bigru_v1/`

---


## Khởi chạy Ứng dụng Di động (Mobile UI)

Sau khi Backend đã chạy (bằng Docker hoặc Venv), bạn cần khởi động ứng dụng UI trên điện thoại.

1. Yêu cầu cài đặt **Node.js (phiên bản 18+)**.
2. Mở cửa sổ Terminal thứ ba và trỏ vào thư mục `ui`:
   ```bash
   cd ui
   ```
3. Cài đặt các dependencies:
   ```bash
   npm install
   ```
4. Cấu hình IP Máy chủ:
   - Mở file `ui/.env` (tạo mới từ `.env.example` nếu chưa có).
   - Đổi `EXPO_PUBLIC_BACKEND_IP` thành địa chỉ **IP mạng LAN (IPv4)** của máy tính bạn đang chạy Backend (ví dụ `192.168.1.100`).
   - *Lưu ý: Không dùng `localhost` vì điện thoại không hiểu `localhost` là máy tính của bạn.*
5. Khởi chạy Expo:
   ```bash
   npx expo start
   # Hoặc npx expo start -c (để xóa cache nếu bạn vừa đổi file .env)
   ```
6. Tải ứng dụng **Expo Go** trên App Store (iOS) hoặc Google Play (Android).
7. Mở camera điện thoại quét mã QR hiện ra trên terminal để bắt đầu trải nghiệm!

## Các câu lệnh Health Check

Kiểm tra xem hệ thống đã hoạt động chính xác chưa bằng cách dán các URL sau vào trình duyệt:

- AI Service Health: [http://localhost:8001/health](http://localhost:8001/health) (kiểm tra trạng thái load model/scaler)
- Backend API Docs: [http://localhost:8000/docs](http://localhost:8000/docs) (kiểm tra Swagger UI)
