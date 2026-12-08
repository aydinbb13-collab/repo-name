<div align="center">
  <img src="assets/banner.svg" alt="FarsiVision AI banner" width="100%" />
  <h1>FarsiVision AI</h1>
  <p>Persian-first computer vision workbench | آزمایشگاه فارسی بینایی ماشین</p>
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" />
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi" />
  <img alt="Release" src="https://img.shields.io/badge/release-0.1.0-7957dd" />
</div>

## Overview

FarsiVision AI is a local-first, Persian RTL computer vision application. It integrates a pretrained YOLOv8 COCO detector (80 translated categories), EasyOCR for Persian and English, and OpenCV frontal-face localization. It exposes a REST API and a responsive, dependency-free browser workspace. No paid API keys are required.

## Dashboard preview

![Persian RTL dashboard — UI preview, before inference](assets/dashboard.png)

The preview was rendered from the actual HTML/CSS with a mocked local health endpoint; it does not demonstrate model results.

## Features

- Image upload with normalized bounding boxes, Persian labels and confidence scores.
- Browser webcam analysis with explicit permission and sequential frame requests.
- Video analysis: up to 30 sampled frames, approximately one frame per second from the beginning of the video. Counts are observations, not tracked unique objects.
- Persian/English OCR with confidence and copyable text.
- Frontal face location and person counts (no identification or emotion inference).
- Brightness statistic, local JSON export, optional SQLite analysis history and aggregate chart.
- Configurable confidence, CPU or CUDA inference, optional separately obtained custom YOLO weights.
- Docker, REST documentation, CI and automated tests.

## Quick start (Windows)

Install **Python 3.11** with the Windows Python launcher. Extract the project and double-click `start.bat`, or run in PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. The first object/OCR inference needs internet access to obtain the upstream model weights; these large files are deliberately not included. Install dependencies from trusted sources and do not load untrusted `.pt` files. The first request may take longer. CPU is the default. For NVIDIA acceleration, install a CUDA-compatible PyTorch build using [the official installer](https://pytorch.org/get-started/locally/), then in PowerShell set `$env:VISION_DEVICE='0'` before launching. Set `$env:OCR_GPU='1'` if CUDA works for EasyOCR.

Linux/macOS: `python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`, then use the same uvicorn command.

Docker CPU: `docker compose up --build`.

## راهنمای فارسی

- از منوی سمت راست حالت عکس، ویدیو، دوربین یا متن‌خوان را انتخاب کنید.
- فایل را انتخاب کنید و موتورهای مورد نیاز را فعال کنید. آستانه اطمینان را در صورت نیاز تغییر دهید.
- روی شروع تحلیل کلیک کنید. در اولین اجرا دانلود وزن مدل‌ها ممکن است زمان ببرد.
- گزارش فارسی و کادرهای تشخیص را ببینید و نتیجه را با JSON دریافت کنید.
- برای ذخیره تاریخچه تیک ذخیره را بزنید؛ تاریخچه قابل پاک‌سازی است. دوربین ذخیره نمی‌شود.

## API

Open <http://127.0.0.1:8000/docs> for interactive Swagger documentation.

```bash
curl -F "file=@photo.jpg" -F "modes=objects,ocr,faces" -F "confidence=0.35" http://127.0.0.1:8000/api/image
```

See [architecture and configuration](docs/architecture.md), [API reference](docs/api.md) and [limitations](docs/limitations.md).

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The lightweight suite uses mocked ML outputs for API tests and real OpenCV image decoding, brightness calculation and SQLite. It does not evaluate model accuracy or require downloading neural network weights.

## Model credits and licensing

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0 / commercial license options); [licensing](https://www.ultralytics.com/license).
- [EasyOCR](https://github.com/JaidedAI/EasyOCR) (Apache-2.0), [OpenCV](https://github.com/opencv/opencv) (Apache-2.0 for recent versions), [COCO](https://cocodataset.org/).
- Original project assets are vector illustrations, not detection screenshots. Third-party weights and datasets are not redistributed. Project source is provided under AGPL-3.0; see LICENSE for the notice and canonical full license text. Dependencies retain their respective licenses.

## Status and scope

Version 0.1 is an educational implementation, not a production surveillance or safety system. Iranian plate detection, fire/smoke/fall detection and robust scene understanding require validated specialized models/datasets and are not included. The custom model integration is an extension point, not a claim that those detectors work. The app is designed for local single-user operation, not public internet deployment.
