from pathlib import Path
import tempfile, os, logging
from collections import Counter
import cv2
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool
from . import engine, storage
from .labels import LABELS

app=FastAPI(title='FarsiVision AI',version='0.1.0',description='Local Persian computer vision workbench')
STATIC=Path(__file__).parent/'static'
app.mount('/static',StaticFiles(directory=STATIC),name='static')

@app.get('/',include_in_schema=False)
def home(): return FileResponse(STATIC/'index.html')

@app.get('/api/health')
def health(): return {'status':'ok','classes':len(LABELS),'device':os.getenv('VISION_DEVICE','cpu'),'custom_model':bool(os.getenv('CUSTOM_WEIGHTS') and Path(os.getenv('CUSTOM_WEIGHTS')).is_file())}

@app.get('/api/labels')
def labels(): return LABELS

@app.get('/api/history')
def history(): return storage.history()

@app.delete('/api/history')
def clear(): storage.clear(); return {'ok':True}

def options(modes,confidence):
    selected=tuple(dict.fromkeys(modes.split(',')))
    if not selected or not set(selected)<={'objects','faces','ocr','custom'} or not .1<=confidence<=.95:
        raise HTTPException(422,'تنظیمات نامعتبر')
    return selected

@app.post('/api/image')
async def image(file:UploadFile=File(...),confidence:float=Form(.35),modes:str=Form('objects,faces'),remember:bool=Form(False)):
    selected=options(modes,confidence)
    try:
        data=await file.read(16*1024*1024+1)
        if len(data)>16*1024*1024: raise HTTPException(413,'حداکثر حجم تصویر ۱۶ مگابایت است')
        try: frame=await run_in_threadpool(engine.decode_image,data)
        except (ValueError,cv2.error) as exc: raise HTTPException(400,'تصویر نامعتبر') from exc
        result=await run_in_threadpool(engine.analyze,frame,confidence,selected)
        if remember: await run_in_threadpool(storage.save,'image',result)
        return result
    finally: await file.close()

def analyze_video(path,confidence,modes):
    cap=cv2.VideoCapture(path)
    samples=[]; counts=Counter(); errors=set(); completed=set(); index=0
    try:
        if not cap.isOpened(): raise HTTPException(400,'ویدیو قابل خواندن نیست')
        fps=cap.get(cv2.CAP_PROP_FPS)
        stride=max(1,round(fps)) if 0<fps<240 else 24
        # First 30 sampled frames, bounded decoding work.
        while len(samples)<30 and index<7200:
            ok=cap.grab()
            if not ok: break
            if index%stride==0:
                ok,frame=cap.retrieve()
                if not ok: break
                result=engine.analyze(frame,confidence,modes)
                samples.append({'second':round(index/fps,2) if fps>0 else None,'result':result})
                counts.update(result['counts']); errors.update(result['errors']); completed.update(result['completed'])
            index+=1
        if not samples: raise HTTPException(400,'فریم معتبری پیدا نشد')
    finally: cap.release()
    return {'samples':samples,'counts':dict(counts),'summary':f'تحلیل {len(samples)} فریم نمونه؛ شمارش‌ها مجموع مشاهده‌ها هستند نه اشیای یکتا','errors':sorted(errors),'completed':sorted(completed),'sampled_frames':len(samples)}

@app.post('/api/video')
async def video(file:UploadFile=File(...),confidence:float=Form(.35),modes:str=Form('objects'),remember:bool=Form(False)):
    selected=options(modes,confidence)
    suffix=Path(file.filename or '').suffix.lower()
    if suffix not in {'.mp4','.avi','.mov','.webm','.mkv'}: suffix='.mp4'
    path=None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix,delete=False) as tmp:
            path=tmp.name; total=0
            while chunk:=await file.read(1024*1024):
                total+=len(chunk)
                if total>100*1024*1024: raise HTTPException(413,'حداکثر حجم ویدیو ۱۰۰ مگابایت است')
                tmp.write(chunk)
        result=await run_in_threadpool(analyze_video,path,confidence,selected)
        if remember: await run_in_threadpool(storage.save,'video',result)
        return result
    finally:
        await file.close()
        if path: Path(path).unlink(missing_ok=True)
