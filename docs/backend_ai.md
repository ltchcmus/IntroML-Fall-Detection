# Backend AI - Fall Detection

Tài liệu này là nguồn đọc nhanh chung cho toàn bộ Backend AI: kiến trúc, pipeline xử lý, model, tracker, API, cấu hình, kiểm thử và các giới hạn hiện tại.

## 1. Phạm vi

Backend AI nhận video có một hoặc nhiều người và trả về dự đoán `fall`/`non_fall` riêng cho từng người. Dịch vụ hỗ trợ cả video độc lập (stateless) và chuỗi segment liên tiếp (stateful) cho camera realtime.

Các endpoint:

- `GET /health`: trạng thái classifier, scaler và pose model.
- `GET /api/v1/model`: contract và metadata của model đang active.
- `POST /api/v1/predictions/video`: upload video và chạy toàn bộ pipeline.
- `POST /api/v1/predictions/segment`: xử lý segment mới và giữ tracker/rolling timeline theo camera stream.
- Swagger: `http://127.0.0.1:8000/docs`.

## 2. Kiến trúc code

```text
code/backend-ai/
|-- models/                         # Artifacts, không commit Git
|-- scripts/
|   `-- visualize_tracking.py       # Xuất video có skeleton + track_id
|-- src/fall_detection_ai/
|   |-- api/                        # FastAPI routes và dependency wiring
|   |-- core/                       # Settings và error contract
|   |-- domain/                     # Dataclass trao đổi giữa các tầng
|   |-- inference/                  # Kiến trúc TCN/BiGRU để load state_dict
|   |-- infrastructure/             # Adapter Ultralytics YOLO Pose
|   |-- preprocessing/              # Sampling, normalize, dynamic features
|   |-- services/                   # Video/segment pipeline, stream state, model loading
|   |-- tracking/                   # ByteTrack adapter và custom tracker
|   `-- visualization.py            # Vẽ bbox, skeleton và ID
`-- tests/                          # Unit, integration và API tests
```

`ignore_references/` chỉ chứa notebook, report và code train để đối chiếu. Runtime không import hoặc gọi hàm từ thư mục này.

## 3. Luồng xử lý

```text
Video hoặc segment upload
  -> Decode và lấy mẫu theo PROCESSING_FPS
  -> YOLO Pose phát hiện tất cả người trong từng frame
  -> ByteTrack riêng của video/stream gán track_id
  -> Một timeline COCO-17 riêng cho mỗi track_id
  -> Nội suy keypoint confidence thấp
  -> Chọn 32 frame
  -> Body normalization
  -> Dynamic features từ toàn timeline của người đó
  -> StandardScaler
  -> Classifier hai nhánh (TCN, BiGRU hoặc ST-GCN)
  -> Xác suất fall và threshold theo sensitivity
```

Kích thước pose và FPS đều lấy từ cấu hình, không fix cứng trong thuật toán. Cấu hình local hiện dùng `320` và `15 FPS` để giảm latency CPU.

Ultralytics nhận `POSE_INPUT_SIZE` và tự letterbox ảnh trước inference, nên không kéo méo tỷ lệ khung hình. Keypoint output được đưa về tọa độ normalized `[0, 1]` trên frame gốc.

## 4. Pose estimation và tracking nhiều người

### 4.1 Ý nghĩa `track_id`

`track_id` là ID tạm của một người trong một video hoặc trong đúng một `(camera_id, stream_id)`, không phải ID user/account. Nếu camera thấy bốn người, pipeline duy trì bốn timeline skeleton và dự đoán riêng cho từng timeline.

ID bắt đầu từ `1` ở mỗi video/stream. Với endpoint segment, ID được duy trì qua các request liên tiếp cho đến khi stream bị reset. ID không có ý nghĩa giữa hai camera hoặc hai `stream_id`.

### 4.2 Tracking backend

Backend AI hỗ trợ hai implementation có cùng output contract:

- `bytetrack` là mặc định. YOLO Pose dùng chung chỉ chạy detection; `ByteTrackAdapter` đưa bbox/confidence vào trực tiếp `BYTETracker.update()`. Mỗi video hoặc stream có một BYTETracker và bộ đếm ID độc lập, vì vậy frame của nhiều camera có thể xen kẽ mà không dùng chung tracker state. Cấu hình association vẫn lấy nguyên từ `bytetrack.yaml`.
- `custom` là `MultiPersonTracker` tự cài đặt trước đây, được giữ lại để fallback và benchmark A/B.

ByteTrack dùng Kalman motion model và ghép hai giai đoạn, trong đó detection confidence thấp có thể cứu lại track. Backend truyền ngưỡng detection riêng `BYTETRACK_CONFIDENCE_THRESHOLD=0.10`; các threshold association lấy từ `bytetrack.yaml` của Ultralytics. ByteTrack không có ReID và camera-motion compensation. Tài liệu chính thức: <https://docs.ultralytics.com/modes/track/>.

Custom tracker thực hiện:

1. Dự đoán bbox tiếp theo bằng vận tốc bbox đơn giản từ hai frame gần nhất.
2. Tạo ma trận chi phí giữa các track active và toàn bộ pose detection mới.
3. Dùng `scipy.optimize.linear_sum_assignment`, tức Hungarian assignment, để tìm phép ghép toàn cục có chi phí thấp nhất.
4. Giữ ID cho detection được ghép; tạo ID mới cho detection chưa ghép.
5. Giữ track bị mất tối đa `TRACKER_MAX_MISSING_FRAMES`, mặc định 15 frame.

Chi phí ghép mặc định:

```text
cost = 0.55 * (1 - bbox_iou)
     + 0.30 * center_distance
     + 0.15 * pose_distance
```

Một cặp bị loại nếu đồng thời `IoU < 0.05` và khoảng cách tâm lớn hơn `0.35` trên hệ tọa độ normalized.

Cả hai tracker đều không có ReID, vì vậy vẫn có thể đổi ID khi hai người giao nhau mạnh, bị che khuất lâu hoặc rời rồi quay lại frame. So sánh tracker cần xem đồng thời số track bị phân mảnh, ID switch và tốc độ; không chọn chỉ dựa trên latency.

### 4.3 Timeline skeleton

Mỗi track lưu:

- `source_frame_indices`: frame gốc trong video.
- `timestamps_seconds`: timestamp thực.
- `xy`: shape `(T, 17, 2)`.
- `confidence`: shape `(T, 17)`.
- `observed`: frame có detection thật hay padding do mất dấu ngắn.

## 5. Tiền xử lý đầu vào model

### 5.1 Quyền sở hữu sliding window

Endpoint video độc lập không thực hiện sliding window. Với realtime, Backend Web gửi các segment liên tiếp, không chồng lặp, thường mỗi 2 giây. Endpoint segment chỉ chạy pose trên segment mới rồi giữ rolling skeleton timeline ở Backend AI; cửa sổ mặc định là 6 giây. Người có ít hơn `MINIMUM_TRACK_FRAMES` frame quan sát sẽ không được đưa vào classifier.

Backend Web không cần gửi lại các frame cũ để tạo cửa sổ. Duplicate, sequence cũ, sequence nhảy và timestamp đi lùi được kiểm tra trước khi decode/pose. Gap vượt `STREAM_GAP_RESET_SECONDS` hoặc đổi `stream_id` sẽ tạo tracker và rolling buffer mới.

### 5.2 Chọn 32 frame

Inference không biết nhãn thật trước khi dự đoán, vì vậy không thể chọn sampler `fall` hoặc `non_fall` dựa trên ground truth như pipeline training cũ.

Chiến lược mặc định `hybrid` chia timeline thành 32 bin theo thời gian, rồi chọn frame tốt nhất trong mỗi bin dựa trên motion và confidence. Video ngắn hơn 32 frame được nội suy tuyến tính. Có thể đổi sang `uniform` bằng `SAMPLING_STRATEGY`.

Đây là điểm cần đồng bộ trong lần train tiếp theo: training và inference nên dùng cùng một chiến lược label-agnostic để tránh distribution shift.

### 5.3 Body normalization

Chuỗi 32 frame được center theo trung điểm hông trái/phải, scale theo median torso length của toàn sequence và giữ confidence làm kênh thứ ba.

Tensor cuối có shape `(32, 17, 3)` gồm `x_body`, `y_body`, `confidence`.

### 5.4 Dynamic features

Dynamic features được tính trên toàn timeline gần nhất của từng người trước sampling 32 frame. FPS được suy ra từ timestamp thật của track thay vì lấy cứng từ `PROCESSING_FPS`; cờ `USE_FPS_FOR_DERIVATIVES` vẫn giữ đúng contract lúc train. Các nhóm chính gồm motion, velocity, acceleration, body center, trunk angle, bbox/aspect ratio, confidence, missing rate và jitter.

TCN nhận đúng 101 chiều theo cache dùng trong `train.py`:

1. `num_frames_source`.
2. `assumed_fps`.
3. `use_fps_for_derivatives`.
4. 98 feature còn lại theo thứ tự alphabet, bỏ `assumed_fps` trùng trong vector dynamic.

BiGRU và ST-GCN nhận 99 dynamic feature theo thứ tự alphabet. Checkpoint ST-GCN lưu
`feature_scaler_mean` và `feature_scaler_scale` ngay trong `best_model.pth`; runtime ưu tiên
scaler nhúng này để checkpoint và scaler không bị ghép nhầm phiên bản.

Loader kiểm tra số chiều trước scaler/model. Nếu schema thay đổi, API trả `FEATURE_SCHEMA_MISMATCH` thay vì âm thầm dự đoán sai.

## 6. Model và artifacts

### 6.1 Model được hỗ trợ

Runtime hỗ trợ `bigru`, `tcn` và `stgcn`. Model active được chọn bằng `MODEL_ARCHITECTURE`
và `MODEL_PATH`. Ví dụ dùng ST-GCN:

```text
MODEL_ARCHITECTURE=stgcn
MODEL_PATH=models/stgcn_v1/best_model.pth
```

ST-GCN v1:

- Dynamic feature dimension: `99`, scaler nằm trong checkpoint.
- Skeleton input: `(32, 17, 3)`, chuyển thành `(3, 32, 17)` trong model.
- ST-GCN channels: `[64, 64, 128]`, graph COCO-17 chuẩn hóa đối xứng.
- Skeleton embedding: `128`.
- Dynamic encoder: `99 -> 128 -> 128`.
- Fusion: `128 + 128 = 256`.
- Classifier: `256 -> 128 -> 2`.
- Output: hai logits `[non_fall, fall]`; inference dùng softmax và lấy lớp `fall`.

### 6.2 Artifacts hiện có

```text
models/
|-- tcn_v1/
|   |-- best_model.pth
|   `-- feature_scaler.pkl
|-- bigru_v1/
|   |-- best_model.pth
|   `-- feature_scaler.pkl
`-- stgcn_v1/
    `-- best_model.pth
```

Runtime hỗ trợ load `tcn`, `bigru` và `stgcn`. Với `stgcn_v1`, scaler 99 chiều được
đọc trực tiếp từ checkpoint thay vì yêu cầu file riêng.

Pose model là artifact độc lập tại `models/yolov8n-pose.pt`. Mặc định `POSE_MODEL_AUTO_DOWNLOAD=true`: nếu file chưa tồn tại, adapter dùng downloader của Ultralytics để tải asset `yolov8n-pose.pt` ở lần inference pose đầu tiên. Có thể tắt cơ chế này cho môi trường production offline.

### 6.3 Khi nào model được load

`get_pipeline_service()` là dependency singleton và được preload trong FastAPI lifespan. Khi mỗi worker process khởi động:

1. `ModelService` đọc scaler.
2. Thử load checkpoint dạng TorchScript.
3. Nếu là state-dict checkpoint, đọc `config`, feature dimension, scaler nhúng nếu có và dựng architecture.
4. Load state dict với `strict=True`.
5. Chuyển model sang `INFERENCE_DEVICE` và gọi `eval()`.

Checkpoint và scaler chỉ load một lần trong mỗi worker process. `/health` và `/api/v1/model` cho biết trạng thái thực tế.

Scaler được train bằng scikit-learn 1.6.1. Sau khi unpickle artifact tin cậy, runtime lấy `mean_` và `scale_` để chuẩn hóa bằng NumPy, giảm phụ thuộc vào thay đổi implementation của scikit-learn.

## 7. Prediction và threshold

Model trả một xác suất fall cho toàn timeline của từng track trong clip đầu vào.

| Sensitivity | Threshold | Ý nghĩa |
| --- | ---: | --- |
| `low` | 0.75 | Ít cảnh báo nhầm hơn, dễ bỏ sót hơn |
| `medium` | 0.50 | Mặc định |
| `high` | 0.35 | Ưu tiên recall, có thể tăng false positive |

Một người chỉ là fall nếu xác suất của track vượt threshold và đồng thời qua quality gate cùng
fall-motion confirmation. Video là fall nếu ít nhất một người có `fall_detected=true`.

### 7.1 Pose quality gate

Track thiếu keypoint được trả về `non_fall` với `fall_probability=0` và không gọi classifier.
Các điều kiện mặc định:

| Điều kiện | Ngưỡng |
| --- | ---: |
| Frame có ít nhất một vai và một hông | `>= 40%` timeline |
| Trung vị số keypoint có confidence `>= 0.20` | `>= 6/17` |

### 7.2 Fall-motion confirmation

Khi xác suất model đã vượt sensitivity threshold, chuyển động phải có hạ tâm nhanh, đổi góc
thân và kết thúc thấp hoặc ngang:

| Điều kiện | Ngưỡng mặc định |
| --- | ---: |
| Tâm cơ thể hạ trong một cặp thời điểm | `>= 0.45` chiều dài torso |
| Thời gian cho độ hạ trên | `<= 2.00 giây` |
| Vận tốc hạ tâm | `>= 0.35 torso/giây` |
| Mức thay đổi góc thân | `>= 20 độ` |
| Góc thân trung vị ở 25% frame cuối | `>= 40 độ` |
| Tâm cuối thấp hơn baseline 25% frame đầu | `>= 0.25` chiều dài torso |

Hai điều kiện cuối về tư thế được kết hợp bằng `OR`: chỉ cần góc thân đủ ngang hoặc tâm cuối
đủ thấp. Các nhóm còn lại (hạ tâm, vận tốc và đổi góc) vẫn bắt buộc đồng thời đạt.

Góc thân bằng `0 độ` khi thẳng đứng và tiến gần `90 độ` khi nằm ngang. Tọa độ tâm được
chia cho median chiều dài vai-hông, nên rule ít phụ thuộc người đứng gần hay xa camera.
`fall_probability` vẫn là xác suất gốc của model khi pose đủ chất lượng; `fall_detected`
mới là kết luận cuối sau threshold và motion confirmation.

## 8. API contract

### 8.1 Upload video

```http
POST /api/v1/predictions/video
Content-Type: multipart/form-data
```

Form fields:

- `file`: `.mp4`, `.avi`, `.mov`, `.mkv` hoặc `.webm`.
- `sensitivity`: `low`, `medium` hoặc `high`.
- `tracker_backend`: `bytetrack` hoặc `custom`; bỏ trống thì dùng `TRACKING_BACKEND`.

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/v1/predictions/video `
  -F "file=@sample.mp4" `
  -F "sensitivity=medium" `
  -F "tracker_backend=bytetrack"
```

Response rút gọn:

```json
{
  "request_id": "...",
  "tracking_backend": "bytetrack",
  "fall_detected": true,
  "tracks_detected": 3,
  "people_analyzed": 3,
  "people": [
    {
      "track_id": 2,
      "fall_detected": true,
      "prediction": "fall",
      "fall_probability": 0.93,
      "selected_frame_indices": [0, 3, 6]
    }
  ],
  "timing": {
    "video_decode_ms": 120.0,
    "pose_tracking_ms": 2400.0,
    "preprocessing_ms": 15.0,
    "model_inference_ms": 4.0,
    "pipeline_ms": 2600.0,
    "api_total_ms": 2620.0
  }
}
```

`tracks_detected` có thể lớn hơn `people_analyzed` nếu track xuất hiện quá ngắn.

### 8.2 Segment realtime stateful

```http
POST /api/v1/predictions/segment
Content-Type: multipart/form-data
```

Form fields bắt buộc:

- `camera_id`: ID camera ổn định.
- `stream_id`: ID mới sau mỗi lần camera/source restart.
- `sequence_number`: số nguyên tăng đúng 1 trong một stream; sequence đầu có thể bắt đầu từ giá trị bất kỳ.
- `segment_start_seconds`, `segment_end_seconds`: khoảng thời gian monotonic theo timeline video.
- `file`: segment mới, không chồng lặp với segment trước.
- `sensitivity`: tùy chọn, mặc định `medium`.

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/v1/predictions/segment `
  -F "file=@segment-0007.mp4" `
  -F "camera_id=lobby-1" `
  -F "stream_id=boot-20260715-01" `
  -F "sequence_number=7" `
  -F "segment_start_seconds=14" `
  -F "segment_end_seconds=16" `
  -F "sensitivity=medium"
```

Response trả `state_reset`, `reset_reason`, `tracks_active`, prediction từng người và timing của riêng segment. `reset_reason` có thể là `new_stream`, `stream_changed` hoặc `gap_exceeded`. Prediction dùng rolling timeline gần nhất, nhưng chỉ trả các track quan sát được trong segment hiện tại.

Mỗi camera chỉ xử lý một segment tại một thời điểm; request thứ hai nhận `STREAM_BUSY` thay vì xếp queue vô hạn. Camera khác có state riêng và có thể decode/preprocess đồng thời, còn YOLO Pose dùng lock chung để giới hạn inference trên CPU.

State nằm trong RAM của process. Khi chạy nhiều Uvicorn worker phải dùng sticky routing theo `camera_id` hoặc chuyển registry sang kho state/worker chuyên trách; nếu request cùng stream rơi vào worker khác thì tracker không thể tiếp nối. Restart process cũng làm mất state, Backend Web cần đổi `stream_id` hoặc gửi lại sequence đầu như stream mới.

### 8.3 Error contract

```json
{
  "error": true,
  "code": "MODEL_NOT_READY",
  "message": "..."
}
```

Các lỗi chính: `INVALID_VIDEO`, `VIDEO_TOO_LARGE`, `POSE_MODEL_NOT_READY`, `MODEL_NOT_READY`, `FEATURE_SCHEMA_MISMATCH`, `STREAM_BUSY`, `DUPLICATE_OR_OLD_SEGMENT`, `OUT_OF_ORDER_SEGMENT`, `SEGMENT_TIMESTAMP_REWIND`, `INVALID_SEGMENT_TIMELINE`, `SEGMENT_TOO_MANY_FRAMES` và `STREAM_CAPACITY_EXCEEDED`.

## 9. Cấu hình quan trọng

Toàn bộ cấu hình nằm trong `.env`; giá trị mẫu ở `.env.example`.

| Biến | Mặc định | Mục đích |
| --- | --- | --- |
| `MODEL_PATH` | `models/bigru_v1/best_model.pth` | Checkpoint classifier active |
| `MODEL_ARCHITECTURE` | `tcn` | Architecture: `bigru`, `tcn` hoặc `stgcn` |
| `SCALER_PATH` | `models/bigru_v1/feature_scaler.pkl` | Scaler ngoài; ST-GCN ưu tiên scaler nhúng trong checkpoint |
| `POSE_MODEL_PATH` | `models/yolov8n-pose.pt` | YOLO Pose weights |
| `POSE_MODEL_AUTO_DOWNLOAD` | `true` | Tự tải weights từ Ultralytics khi thiếu |
| `INFERENCE_DEVICE` | `cpu` | Device inference |
| `POSE_INPUT_SIZE` | `320` | Kích thước inference pose |
| `PROCESSING_FPS` | `15` | FPS tối đa backend xử lý |
| `TARGET_FRAMES` | `32` | Chiều thời gian classifier |
| `TRACKING_BACKEND` | `bytetrack` | Tracker mặc định |
| `BYTETRACK_CONFIG` | `bytetrack.yaml` | Config ByteTrack của Ultralytics |
| `BYTETRACK_CONFIDENCE_THRESHOLD` | `0.10` | Detection confidence đưa vào ByteTrack |
| `TRACKER_MAX_MISSING_FRAMES` | `15` | Giữ track khi mất detection |
| `MAX_UPLOAD_SIZE_MB` | `200` | Giới hạn upload |
| `STREAM_ROLLING_WINDOW_SECONDS` | `6` | Thời lượng skeleton giữ cho prediction |
| `STREAM_MAX_FRAMES_PER_TRACK` | `256` | Chặn số observation trên mỗi track |
| `STREAM_MAX_TRACKS` | `64` | Chặn số rolling track trên mỗi stream |
| `STREAM_TRACK_RETENTION_SECONDS` | `3` | Xóa track biến mất quá lâu |
| `STREAM_STATE_TTL_SECONDS` | `120` | Xóa camera state không hoạt động |
| `STREAM_GAP_RESET_SECONDS` | `3` | Reset tracker khi timeline gián đoạn quá lâu |
| `STREAM_MAX_ACTIVE_STATES` | `128` | Chặn tổng số camera state trong process |
| `SEGMENT_MAX_FRAMES` | `600` | Chặn số frame decode trong một segment |

Các threshold, trọng số tracker và sampler đều có trong `.env.example`.

## 10. Chạy local

```powershell
cd code/backend-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env
uvicorn fall_detection_ai.main:app --reload
```

## 11. Docker

```powershell
cd code/backend-ai
docker build -t fall-detection-ai .
docker run --rm -p 8000:8000 `
  -v ${PWD}\models:/app/models `
  fall-detection-ai
```

Image dùng Python slim, PyTorch/torchvision CPU và không copy model vào image. Mount `models/` khi chạy.

## 12. Test và kiểm tra trực quan

```powershell
cd code/backend-ai
pytest
ruff check src tests scripts
```

Test bao phủ API contract, sampler, body normalization, dynamic features, tracker qua đổi thứ tự detection/occlusion ngắn, gom timeline nhiều người và renderer.

Xuất video có bbox, skeleton và ID:

```powershell
python scripts/visualize_tracking.py `
  --input sample.mp4 `
  --output artifacts/tracking.mp4 `
  --tracker bytetrack
```

Gọi API và lưu kết quả model theo từng `track_id`:

```powershell
python scripts/test_video_api.py `
  --input sample.mp4 `
  --output-json artifacts/prediction.json `
  --tracker bytetrack
```

Benchmark custom và ByteTrack qua HTTP API, gồm warm-up và nhiều lượt đo:

```powershell
python scripts/benchmark_pipeline.py `
  --input sample.mp4 `
  --warmup 1 `
  --runs 3 `
  --output-json artifacts/benchmark.json
```

Timing response gồm đọc upload, decode video, pose+tracking, gom track, preprocessing, model inference, pipeline server và tổng thời gian nhìn từ client. `pose_tracking_ms` hiện gộp YOLO Pose với lời gọi `BYTETracker.update()`; adapter chưa tách hai timer con.

Performance test dùng model/video thật được tách khỏi unit test và mặc định skip:

```powershell
$env:RUN_PERFORMANCE_TESTS="1"
pytest -m performance -s
```

Đặt thêm `MAX_PIPELINE_API_MS` nếu muốn kiểm tra SLA trên một máy benchmark cố định. Không nên đặt ngưỡng tốc độ tuyệt đối trong unit test chạy trên nhiều loại máy.

Baseline local CPU ngày 2026-07-12 trên clip 5.93 giây, sau 1 warm-up và 3 lượt đo: custom có `api_total_ms` trung bình khoảng 28,542 ms; ByteTrack khoảng 15,835 ms. ByteTrack nhanh hơn trong lần đo này nhưng tạo 11 track so với 9 của custom, nên cần xem video annotated và tune config trước khi kết luận tracker tốt hơn.

Nên kiểm tra bằng video có 3-4 người, người giao nhau, ra/vào frame và che khuất tạm thời.

## 13. Quy ước artifacts và file sinh tự động

- `models/`, `data/`, `artifacts/`, `runs/`, `logs/` không commit Git.
- `src/fall_detection_ai.egg-info/` do `pip install -e` sinh ra, không phải source code và đã được ignore.
- Không load model hoặc dữ liệu từ `ignore_references/`.
- Checkpoint, scaler và feature schema phải được version cùng nhau trong một thư mục model.

## 14. Việc còn lại

- Đánh giá tracker bằng video thực nhiều người và đo ID switch.
- Đồng bộ sampler label-agnostic giữa lần train tiếp theo và inference.
- Đánh giá sticky routing hoặc stream worker chuyên trách trước khi scale nhiều process/host.
- Thêm persistent/distributed state nếu cần giữ tracking qua restart hoặc cân bằng tải tự do.
- Đánh giá A/B BiGRU, TCN và ST-GCN trên cùng video thực tế và cùng threshold.
