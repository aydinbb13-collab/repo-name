# Architecture

```mermaid
flowchart LR
    A[RTL browser workspace] -->|Multipart upload| B[FastAPI]
    B --> C[Validation and decoding]
    C --> D[YOLO object detector]
    C --> E[EasyOCR fa/en]
    C --> F[OpenCV face localization]
    D --> G[Persian results and normalized boxes]
    E --> G
    F --> G
    G --> A
    G -->|Opt-in| H[(SQLite)]
```

The model loader is lazy and cached; a process-wide lock serializes model inference. API routes run CPU-intensive operations in a thread pool. Image coordinates are normalized so the browser can draw bounding boxes at different sizes. Video uploads are temporarily stored and cleaned in a finally block. SQLite history is limited to 200 records, and the API returns up to 100 recent ones.

## Configuration

| Environment variable | Default | Description |
|---|---|---|
| VISION_DEVICE | cpu | Ultralytics device, e.g. 0 for CUDA |
| YOLO_WEIGHTS | yolov8n.pt | Trusted pretrained model |
| OCR_GPU | 0 | 1 enables GPU for EasyOCR |
| CUSTOM_WEIGHTS | unset | Local path to trusted, compatible custom YOLO weights |
| VISION_DB | data/history.sqlite3 | Local history database |

## Extension ideas

Train and evaluate a specialized detector with a properly licensed dataset. Configure CUSTOM_WEIGHTS, then enable the custom model checkbox. Add translations in app/labels.py. For Iranian plates, a separate detector and validated recognition pipeline are necessary; generic OCR is not a plate reader. For tracking, add a tracking API and explicitly measure unique-object accuracy. For robust scene classification, integrate a dedicated trained model. Do not equate lighting statistics with indoor/outdoor or day/night.
