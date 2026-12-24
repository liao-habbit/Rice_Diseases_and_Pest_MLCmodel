import sqlite3
import uuid
from contextlib import closing
from datetime import datetime
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent / "records"
(ROOT / "images").mkdir(parents=True, exist_ok=True)
DB = ROOT / "feedback_multi.db"   # 新檔名，避免和舊資料表衝突

with closing(sqlite3.connect(DB)) as con, con:
    con.execute("""CREATE TABLE IF NOT EXISTS records (
        id TEXT PRIMARY KEY, created_at TEXT, model TEXT,
        original_path TEXT, note TEXT, evaluated INTEGER DEFAULT 0)""")
    con.execute("""CREATE TABLE IF NOT EXISTS labels (
        record_id TEXT, label TEXT, predicted INTEGER, confidence REAL,
        cam_path TEXT, is_correct TEXT, cam_eval TEXT)""")

def create_record(model, original, predictions):
    rid = uuid.uuid4().hex
    orig_path = ROOT / "images" / f"{rid}_original.png"
    original.save(orig_path)
    with closing(sqlite3.connect(DB)) as con, con:
        con.execute("""INSERT INTO records (id, created_at, model, original_path)
                       VALUES (?,?,?,?)""",
                    (rid, datetime.now().isoformat(timespec="seconds"),
                     model, str(orig_path)))
        for i, (name, conf, overlay) in enumerate(predictions):
            path = ROOT / "images" / f"{rid}_cam{i}.png"
            overlay.save(path)
            con.execute("""INSERT INTO labels (record_id, label, predicted,
                           confidence, cam_path) VALUES (?,?,1,?,?)""",
                        (rid, name, conf, str(path)))
    return rid

def save_feedback(rid, results, missed, note):
    with closing(sqlite3.connect(DB)) as con, con:
        for name, (is_correct, cam_eval) in results.items():
            con.execute("""UPDATE labels SET is_correct=?, cam_eval=?
                           WHERE record_id=? AND label=?""",
                        (is_correct, cam_eval, rid, name))
        # 重新送出時，先清掉舊的漏判紀錄
        con.execute("DELETE FROM labels WHERE record_id=? AND predicted=0", (rid,))
        con.executemany("""INSERT INTO labels (record_id, label, predicted)
                           VALUES (?,?,0)""", [(rid, n) for n in missed])
        con.execute("UPDATE records SET note=?, evaluated=1 WHERE id=?",
                    (note, rid))

def summary():
    with closing(sqlite3.connect(DB)) as con:
        return pd.read_sql("""
            SELECT r.model AS 模型,
              COUNT(DISTINCT r.id) AS 已評估影像,
              SUM(l.is_correct='預測正確') AS 正確標籤,
              SUM(l.is_correct='預測錯誤') AS 誤判標籤,
              SUM(l.predicted=0) AS 漏判標籤,
              ROUND(AVG(CASE WHEN l.cam_eval IS NULL OR l.cam_eval='無法判斷'
                    THEN NULL ELSE l.cam_eval='有包含病徵' END)*100, 1)
                AS "完整包含病徵(%)"
            FROM records r LEFT JOIN labels l ON l.record_id = r.id
            WHERE r.evaluated=1 GROUP BY r.model""", con)