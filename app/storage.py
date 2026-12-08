import os, json, sqlite3
from datetime import datetime, timezone
from pathlib import Path
from contextlib import contextmanager

@contextmanager
def connect():
    path=Path(os.getenv('VISION_DB','data/history.sqlite3')); path.parent.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(path,timeout=10)
    try:
        db.execute('CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY, created TEXT NOT NULL, kind TEXT NOT NULL, result TEXT NOT NULL)')
        yield db
        db.commit()
    finally: db.close()

def save(kind,result):
    with connect() as db:
        db.execute('INSERT INTO history(created,kind,result) VALUES(?,?,?)',(datetime.now(timezone.utc).isoformat(),kind,json.dumps(result,ensure_ascii=False)))
        db.execute('DELETE FROM history WHERE id NOT IN (SELECT id FROM history ORDER BY id DESC LIMIT 200)')

def history():
    with connect() as db:
        return [dict(id=i,created=t,kind=k,result=json.loads(r)) for i,t,k,r in db.execute('SELECT id,created,kind,result FROM history ORDER BY id DESC LIMIT 100')]

def clear():
    with connect() as db: db.execute('DELETE FROM history')
