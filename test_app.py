import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from app import engine,storage
from app.main import app
from app.labels import LABELS,translate

@pytest.fixture
def client(tmp_path,monkeypatch):
    monkeypatch.setenv('VISION_DB',str(tmp_path/'history.db'))
    return TestClient(app)

@pytest.fixture
def picture():
    ok,data=cv2.imencode('.png',np.full((64,96,3),100,dtype=np.uint8))
    assert ok
    return data.tobytes()

def test_labels():
    assert len(LABELS)==80 and translate('person')=='انسان' and translate('cell phone')=='گوشی همراه'

def test_health(client):
    assert client.get('/api/health').json()['classes']==80
    assert client.get('/').status_code==200
    assert client.get('/static/logo.svg').status_code==200

def test_decode(picture):
    assert engine.decode_image(picture).shape==(64,96,3)
    with pytest.raises(ValueError): engine.decode_image(b'broken')

def test_brightness(picture):
    result=engine.analyze(engine.decode_image(picture),modes=())
    assert result['brightness']==100 and result['light']=='نور متوسط'

def test_real_face_engine_no_faces(picture):
    result=engine.analyze(engine.decode_image(picture),modes=('faces',))
    assert result['faces']==0 and result['completed']==['faces'] and not result['errors']

def test_model_failure_visible(picture,monkeypatch):
    def fail(_): raise RuntimeError('unavailable')
    monkeypatch.setattr(engine,'detector',fail)
    result=engine.analyze(engine.decode_image(picture),modes=('objects',))
    assert result['errors'] and not result['completed']

def test_api_image_and_history(client,picture):
    result=client.post('/api/image',files={'file':('test.png',picture,'image/png')},data={'modes':'faces','remember':'true'})
    assert result.status_code==200 and result.json()['completed']==['faces']
    assert len(client.get('/api/history').json())==1
    assert client.delete('/api/history').json()['ok']
    assert client.get('/api/history').json()==[]

def test_history_default_off(client,picture):
    assert client.post('/api/image',files={'file':('test.png',picture)},data={'modes':'faces'}).status_code==200
    assert client.get('/api/history').json()==[]

def test_invalid_upload(client):
    assert client.post('/api/image',files={'file':('bad.png',b'bad')}).status_code==400

def test_invalid_mode(client,picture):
    assert client.post('/api/image',files={'file':('test.png',picture)},data={'modes':'wrong'}).status_code==422

def test_invalid_threshold(client,picture):
    assert client.post('/api/image',files={'file':('test.png',picture)},data={'confidence':'.99'}).status_code==422

def test_ocr_and_boxes(picture,monkeypatch):
    class Reader:
        def readtext(self,*args,**kwargs): return [([(0,0),(48,0),(48,32),(0,32)],'سلام',.9)]
    monkeypatch.setattr(engine,'reader',lambda:Reader())
    result=engine.analyze(engine.decode_image(picture),modes=('ocr',))
    assert result['texts'][0]['text']=='سلام' and result['texts'][0]['box']==[0,0,.5,.5]

def test_video_samples(tmp_path):
    from app.main import analyze_video
    path=str(tmp_path/'test.avi')
    writer=cv2.VideoWriter(path,cv2.VideoWriter_fourcc(*'MJPG'),5,(64,48))
    if not writer.isOpened(): pytest.skip('MJPG codec unavailable')
    for _ in range(10): writer.write(np.zeros((48,64,3),np.uint8))
    writer.release()
    r=analyze_video(path,.35,('faces',))
    assert r['sampled_frames']==2 and r['completed']==['faces']
