"""정답 코드 서버 저장소 (SQLite)."""
import sqlite3
import threading
from datetime import datetime

from config import DB_PATH

_lock = threading.Lock()
SCHEMA = """
CREATE TABLE IF NOT EXISTS cells (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    position INTEGER,            -- 수업 안 순서 (실행번호와 무관)
    exec_count TEXT,             -- 화면의 실행번호 (참고용)
    status TEXT,                 -- 완성 / 대기 / 검수 필요
    kind TEXT,                   -- 일반 / 확인용
    title TEXT,
    keywords TEXT,
    ocr_raw TEXT,
    code TEXT,                   -- 학생에게 주는 코드 (교정본 또는 원문)
    output TEXT,                 -- 출력 (참고용)
    say TEXT,                    -- 강사 설명 (음성 매칭 — 차후)
    top_cut INTEGER DEFAULT 0,   -- 위가 잘린 채 처음 저장됨
    wide_cut INTEGER DEFAULT 0,  -- 가로 잘림 의심
    fixed_by TEXT,               -- llm / none / manual(운영 화면에서 직접 수정)
    review TEXT,                 -- 검수 필요 사유 (없으면 NULL)
    version INTEGER DEFAULT 1,
    frame TEXT,
    created_at TEXT,             -- 처음 본 시각 (순서는 position = 화면 순서, 시간은 따로 보관)
    updated_at TEXT,
    completed_at TEXT,           -- 처음 '완성'이 된 시각 (복습 흐름·강사 음성 매칭용)
    reads TEXT                   -- 여러 화면에서 읽은 판독 기록 (JSON) — 줄마다 다수결로 ocr_raw를 정함
);
CREATE TABLE IF NOT EXISTS reviews (          -- 복습 교보재 (하루 = 한 편). items = [{id, explain, score}] — 코드는 저장하지 않고 cells에서 읽음
    day TEXT PRIMARY KEY, summary TEXT, items TEXT, by TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS quizzes (          -- 데일리 퀴즈. questions = [{type, cell_id, question, choices?, answer?, model_answer?}]
    day TEXT PRIMARY KEY, questions TEXT, by TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS classes (        -- 수업(노트북) 구분 — 운영 화면 [새 수업 시작] (10-02). 셀은 class_id로 소속
    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, started_at TEXT
);
CREATE TABLE IF NOT EXISTS marks (          -- 수강생 '어려워요' 체크 (10-12) — 시제품은 학생 구분 없이 셀마다 하나 (한 PC 시연)
    cell_id INTEGER PRIMARY KEY, created_at TEXT
);
CREATE TABLE IF NOT EXISTS frames (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT, kind TEXT, n_cells INTEGER, created_at TEXT
);
"""


def conn():
    c = sqlite3.connect(DB_PATH, check_same_thread=False)
    c.row_factory = sqlite3.Row
    return c


_c = conn()
_c.executescript(SCHEMA)
for _col in ('completed_at', 'reads', 'class_id'):                 # 예전 DB에 칸 추가 (class_id: 소속 수업, 없으면 구분 전 셀)
    if _col not in [r[1] for r in _c.execute('PRAGMA table_info(cells)')]:
        _c.execute(f'ALTER TABLE cells ADD COLUMN {_col} {"INTEGER" if _col == "class_id" else "TEXT"}')
        _c.commit()


def now():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def query(sql, args=()):
    with _lock:
        return [dict(r) for r in _c.execute(sql, args).fetchall()]


def execute(sql, args=()):
    with _lock:
        cur = _c.execute(sql, args)
        _c.commit()
        return cur.lastrowid


def cells(visible_only=False, current=False):
    """current=True: 지금 수업(가장 최근 [새 수업 시작])의 셀만 — 짝짓기·순서·실행번호 판단은 수업 안에서만"""
    where, args = [], []
    if visible_only:
        where.append("status = '완성'")
    if current:
        where.append('class_id IS ?')
        args.append(current_class_id())
    return query('SELECT * FROM cells' + (' WHERE ' + ' AND '.join(where) if where else '') + ' ORDER BY position', tuple(args))


# ── 수업(노트북) 구분 ─────────────────────────────────────────────────────
def current_class():
    r = query('SELECT * FROM classes ORDER BY id DESC LIMIT 1')
    return r[0] if r else None


def current_class_id():
    c = current_class()
    return c['id'] if c else None                                  # None = 아직 [새 수업 시작]을 안 누름 (구분 전 셀끼리)


def classes():
    return query('SELECT * FROM classes ORDER BY id')


def start_class(name):
    return execute('INSERT INTO classes (name, started_at) VALUES (?, ?)', (name, now()))


def get(cid):
    r = query('SELECT * FROM cells WHERE id = ?', (cid,))
    return r[0] if r else None


def insert_cell(**f):
    pos = query('SELECT COALESCE(MAX(position), 0) + 1 AS p FROM cells')[0]['p']
    f.setdefault('position', pos)
    f.setdefault('class_id', current_class_id())                   # 지금 수업에 소속
    f['created_at'] = f['updated_at'] = now()
    keys = ', '.join(f)
    return execute(f'INSERT INTO cells ({keys}) VALUES ({", ".join("?" * len(f))})', tuple(f.values()))


def update_cell(cid, **f):
    f['updated_at'] = now()
    sets = ', '.join(f'{k} = ?' for k in f)
    execute(f'UPDATE cells SET {sets} WHERE id = ?', (*f.values(), cid))


def delete_cell(cid):
    execute('DELETE FROM cells WHERE id = ?', (cid,))
    execute('DELETE FROM marks WHERE cell_id = ?', (cid,))


# ── '어려워요' 체크 (10-12) ───────────────────────────────────────────────
def hard_ids():
    return {r['cell_id'] for r in query('SELECT cell_id FROM marks')}


def set_hard(cid, on):
    if on:
        execute('INSERT OR IGNORE INTO marks (cell_id, created_at) VALUES (?, ?)', (cid, now()))
    else:
        execute('DELETE FROM marks WHERE cell_id = ?', (cid,))


def reset():
    execute('DELETE FROM cells')
    execute('DELETE FROM frames')
    execute('DELETE FROM reviews')                                 # 교보재·퀴즈는 셀 번호를 가리키므로 같이 지움
    execute('DELETE FROM quizzes')
    execute('DELETE FROM classes')
    execute('DELETE FROM marks')
    # 셀·화면 번호도 1번부터 다시 (SQLite가 기억한 '지금까지 쓴 가장 큰 번호'를 지움, 10-01 사용자 요청)
    execute("DELETE FROM sqlite_sequence WHERE name IN ('cells', 'frames', 'classes')")


def add_frame(path, kind, n):
    return execute('INSERT INTO frames (path, kind, n_cells, created_at) VALUES (?, ?, ?, ?)', (path, kind, n, now()))
