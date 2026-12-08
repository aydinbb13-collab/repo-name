import os, time, threading
from collections import Counter
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from .labels import translate

LOCK = threading.RLock()

@lru_cache(maxsize=3)
def detector(weights):
    from ultralytics import YOLO
    return YOLO(weights)

@lru_cache(maxsize=1)
def reader():
    import easyocr
    return easyocr.Reader(['fa', 'en'], gpu=os.getenv('OCR_GPU', '0') == '1')

@lru_cache(maxsize=1)
def face_detector():
    return cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def decode_image(data):
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[0]*image.shape[1] > 24_000_000:
        raise ValueError('تصویر نامعتبر یا بیش از حد بزرگ است')
    return image

def box(name, confidence, coords, kind='object'):
    return dict(name=name, label=translate(name), confidence=round(float(confidence), 3) if confidence is not None else None, box=[int(v) for v in coords], kind=kind)

def analyze(image, confidence=.35, modes=('objects',), *, max_side=1280):
    started=time.perf_counter()
    h,w=image.shape[:2]
    scale=min(1., max_side/max(h,w))
    if scale<1: image=cv2.resize(image,(max(1,int(w*scale)),max(1,int(h*scale))))
    h,w=image.shape[:2]
    detections=[]; texts=[]; errors=[]; completed=[]
    if 'objects' in modes or 'custom' in modes:
        sources=[]
        if 'objects' in modes: sources.append(('objects',os.getenv('YOLO_WEIGHTS','yolov8n.pt')))
        if 'custom' in modes:
            custom=os.getenv('CUSTOM_WEIGHTS','')
            if custom and Path(custom).is_file(): sources.append(('custom',custom))
            else: errors.append('مدل اختصاصی تنظیم نشده است')
        for mode, weights in sources:
            try:
                with LOCK:
                    result=detector(weights).predict(image,conf=confidence,imgsz=640,device=os.getenv('VISION_DEVICE','cpu'),verbose=False,max_det=150)[0]
                    for row in result.boxes:
                        name=result.names[int(row.cls.item())]
                        detections.append(box(name,row.conf.item(),row.xyxy[0].tolist(),mode))
                completed.append(mode)
            except Exception as exc:
                errors.append(f'موتور {mode} در دسترس نیست: {type(exc).__name__}')
    if 'faces' in modes:
        try:
            gray=cv2.equalizeHist(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))
            with LOCK: faces=face_detector().detectMultiScale(gray,1.15,5,minSize=(36,36))
            for x,y,bw,bh in faces: detections.append(box('face',None,[x,y,x+bw,y+bh],'face'))
            completed.append('faces')
        except Exception as exc: errors.append(f'خطای تشخیص چهره: {type(exc).__name__}')
    if 'ocr' in modes:
        try:
            with LOCK: lines=reader().readtext(image,detail=1,paragraph=False)
            for points, content, score in lines:
                if score<confidence: continue
                xs,ys=zip(*points)
                texts.append(dict(text=content,confidence=round(float(score),3),box=[int(min(xs)),int(min(ys)),int(max(xs)),int(max(ys))]))
            completed.append('ocr')
        except Exception as exc: errors.append(f'موتور متن‌خوان در دسترس نیست: {type(exc).__name__}')
    counts=dict(Counter(d['label'] for d in detections if d['kind']!='face'))
    brightness=round(float(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).mean()),1)
    parts=[f'{n} مورد {label}' for label,n in counts.items()]
    face_count=sum(d['kind']=='face' for d in detections)
    if 'faces' in completed: parts.append(f'{face_count} چهره')
    if 'ocr' in completed: parts.append(f'{len(texts)} قطعه متن')
    summary='، '.join(parts) if parts else ('موردی با تنظیمات فعلی تشخیص داده نشد' if completed else 'هیچ موتور تحلیلی اجرا نشد')
    if errors: summary+=' — تحلیل ناقص'
    # Coordinates are normalized to source image dimensions for browser overlays.
    for item in detections+texts:
        x1,y1,x2,y2=item['box']; item['box']=[round(max(0,min(1,x1/w)),5),round(max(0,min(1,y1/h)),5),round(max(0,min(1,x2/w)),5),round(max(0,min(1,y2/h)),5)]
    return dict(detections=detections,texts=texts,counts=counts,faces=face_count,people=sum(d['name']=='person' for d in detections),summary=summary,brightness=brightness,light='کم‌نور' if brightness<65 else 'پرنور' if brightness>175 else 'نور متوسط',elapsed_ms=round((time.perf_counter()-started)*1000),errors=errors,completed=completed,width=w,height=h)
