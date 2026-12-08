# Limitations and responsible use

- COCO is limited to 80 categories; it does not recognize every possible object. Small, obscured or unusual objects may be missed.
- OCR may fail on handwriting, stylized fonts, blur and unusual layouts. Check the original before relying on output.
- Haar face localization is not identification, biometric matching or emotion recognition.
- No Iranian plate-specific, fire/smoke, violence, weapon or fall detector weights are supplied; brightness is a heuristic only. No claims of safety-critical reliability.
- Video samples are not an exhaustive frame-by-frame analysis, and counts can repeat the same object. Live mode speed depends on hardware.
- No authentication or public deployment security controls. Keep the server on localhost; do not expose it to untrusted users. Use only media you have permission to process. No uploaded image is intentionally saved; video files are temporary; opt-in metadata may contain private OCR text.
- Full model inference and accuracy require testing on the target machine after dependencies and weights are installed. This project has no accuracy benchmark yet.
