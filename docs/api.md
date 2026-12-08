# REST API

| Method | Path | Purpose |
|---|---|---|
| GET | /api/health | Server status and configuration |
| GET | /api/labels | COCO English-to-Persian mapping |
| POST | /api/image | Image analysis |
| POST | /api/video | Bounded video sample analysis |
| GET | /api/history | Latest opt-in history records |
| DELETE | /api/history | Clear history |

POST routes accept multipart fields: file (required), confidence (0.10–0.95), modes (comma-separated objects,faces,ocr,custom), remember (false by default). Image limit 16 MiB, video 100 MiB. Image results include detections, texts, counts, people, faces, brightness, elapsed_ms, errors and completed. Boxes are [x1,y1,x2,y2] in normalized coordinates. Face confidence is null because the Haar cascade does not provide calibrated probabilities here. Video results include sampled frames and aggregate observations. Individual model failures are exposed in errors; a response with errors is not full success.
