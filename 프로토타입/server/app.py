"""코드 따라잡기 서버 — 정답 코드 서버 + 수집기 + 운영 화면(/admin) + 수강생 웹 화면(/, /home) + 학생 API.
실행: python app.py  → http://localhost:8765/admin (운영), http://localhost:8765/home (수강생), http://localhost:8765/docs (API 문서)
FastAPI + uvicorn (09-29 멘토링 반영, 이전 파이썬 기본 HTTP 서버판은 app.py.bak_20260929_httpserver)"""
import base64
import ctypes
import io
import json
import subprocess
import sys
import time
from pathlib import Path

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)             # 영역 지정과 같은 실제 픽셀 좌표
except Exception:
    pass

import uvicorn
from fastapi import Body, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from PIL import Image
from starlette.exceptions import HTTPException as StarletteHTTPException

import config
import db
import llm
import pipeline
import review
import screen
from collector import Collector

BASE = Path(__file__).resolve().parent
collector = Collector()

app = FastAPI(title='코드 따라잡기 서버', description='정답 코드 서버 · 수강생 API · 운영 API')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['GET', 'POST', 'DELETE', 'OPTIONS'],
                   allow_headers=['Content-Type'])
Json = Body(default={})                                          # 요청 본문 = JSON 객체 (없으면 {})


def J(obj, code=200):
    """응답은 전부 한글 그대로의 JSON (이전 서버와 같은 모양)."""
    return Response(json.dumps(obj, ensure_ascii=False), status_code=code, media_type='application/json; charset=utf-8')


def decode_image(data_url):
    b64 = data_url.split(',', 1)[1] if ',' in data_url else data_url
    return Image.open(io.BytesIO(base64.b64decode(b64)))


# ── 오류 응답: 어떤 경로든 {'error': ...} 한 가지 모양 (화면은 r.error만 보면 됨) ──
@app.exception_handler(StarletteHTTPException)
def _http_error(request: Request, e: StarletteHTTPException):
    return J({'error': 'not found' if e.status_code == 404 else str(e.detail)}, e.status_code)


@app.exception_handler(RequestValidationError)
def _bad_request(request: Request, e: RequestValidationError):
    err = (e.errors() or [{}])[0]
    return J({'error': f"요청 형식 오류: {err.get('msg', '')} ({'/'.join(map(str, err.get('loc', ())))})"}, 400)


@app.exception_handler(Exception)
def _server_error(request: Request, e: Exception):
    return J({'error': f'{type(e).__name__}: {e}'}, 500)


# ── 화면 ──
@app.get('/admin', include_in_schema=False)
def admin_page():
    return FileResponse(BASE / 'static' / 'admin.html', media_type='text/html; charset=utf-8')


@app.get('/', include_in_schema=False)
@app.get('/home', include_in_schema=False)                       # 수강생 웹 화면 (홈·코드 따라가기·복습 교보재·데일리 퀴즈)
def home_page():
    return FileResponse(BASE / 'static' / 'home.html', media_type='text/html; charset=utf-8')


@app.get('/static/{name}', include_in_schema=False)
def static_file(name: str):
    f = BASE / 'static' / Path(name).name
    if not f.is_file():
        return J({'error': 'not found'}, 404)
    ctype = 'application/javascript; charset=utf-8' if f.suffix == '.js' else 'text/html; charset=utf-8'
    return FileResponse(f, media_type=ctype)


@app.get('/screen.png', include_in_schema=False)
def screen_png():
    f = config.DATA / 'screen.png'
    return FileResponse(f, media_type='image/png') if f.exists() else J({'error': 'not found'}, 404)


@app.get('/frames/{name}', include_in_schema=False)
def frame_png(name: str):
    f = config.FRAMES / Path(name).name
    return FileResponse(f, media_type='image/png') if f.is_file() else J({'error': 'not found'}, 404)


# ── 수강생 웹 화면 API ──
@app.get('/api/days', tags=['수강생'])
def days():                                                      # 수업 날짜 목록 (셀 수·교보재·퀴즈 유무)
    return J(review.days())


@app.get('/api/lesson', tags=['수강생'])
def lesson(day: str = ''):                                       # 그날 완성 셀 목록 (수업 흐름)
    return J(review.lesson(day))


@app.get('/api/review', tags=['수강생'])
def get_review(day: str = ''):                                   # 그날 교보재 (없으면 null)
    return J(review.get_review(day))


@app.get('/api/reviews', tags=['수강생'])
def all_reviews():                                               # 과목 전체 교보재
    return J(review.all_reviews())


@app.get('/api/quiz', tags=['수강생'])
def get_quiz(day: str = ''):                                     # 그날 퀴즈 (정답은 빼고)
    return J(review.get_quiz(day))


@app.post('/api/find', tags=['수강생'])
def find(b: dict = Json):                                        # 다음 코드 받기: 내 코드 / 문장 / 화면 캡처로 위치 찾기
    img = decode_image(b['image']) if b.get('mode') == 'image' else None
    return J(pipeline.find(b.get('mode', 'code'), b.get('text'), img))


@app.post('/api/hard', tags=['수강생'])
def hard(b: dict = Json):                                        # '어려워요' 체크/해제 {cell_id, on} (10-12) — 퀴즈에 그 셀 문제를 넣음
    cid = int(b['cell_id'])
    if not db.get(cid):
        return J({'error': '없는 셀입니다.'}, 404)
    db.set_hard(cid, bool(b.get('on', True)))
    return J({'cell_id': cid, 'hard': cid in db.hard_ids()})


@app.post('/api/explain', tags=['수강생'])
def explain(b: dict = Json):                                     # 코드 설명 (강사 설명 우선, 없으면 AI 설명)
    return J(pipeline.explain(b.get('code', '')))


@app.post('/api/review', tags=['수강생'])
def build_review(b: dict = Json):                                # 교보재 만들기 (이미 있으면 그대로, rebuild면 다시)
    day = b.get('day', '')
    return J((not b.get('rebuild') and review.get_review(day)) or review.build_review(day))


@app.post('/api/quiz', tags=['수강생'])
def build_quiz(b: dict = Json):                                  # 퀴즈 만들기
    day = b.get('day', '')
    return J((not b.get('rebuild') and review.get_quiz(day)) or review.build_quiz(day))


@app.post('/api/quiz/grade', tags=['수강생'])
def grade(b: dict = Json):                                       # 채점: 정답 여부 + 내 답과 정답의 차이 설명
    return J(review.grade(b.get('day', ''), int(b.get('index', -1)), b.get('answer', '')))


# ── 운영 API ──
@app.get('/api/status', tags=['운영'])
def status():
    cfg = config.load()
    return J({'ok': True, 'capturing': collector.running, 'region': cfg['region'],
              'llm': llm.available(), 'model': llm.model_name(), 'stats': collector.stats,
              'timer': collector.timer_info(),
              'cells': len(db.cells()), 'visible': len(db.cells(visible_only=True)),
              'class': db.current_class()})


@app.get('/api/cells', tags=['운영'])
def cells():
    return J(db.cells())


@app.post('/api/capture', tags=['운영'])
def capture(b: dict = Json):                                     # 수동 캡처 (안전장치)
    return J(collector.capture_now())


@app.post('/api/ingest', tags=['운영'])
def ingest(b: dict = Json):                                      # 이미지 파일로 넣기 (시험·녹화 화면용)
    return J(pipeline.ingest(decode_image(b['image']), source='upload'))


@app.post('/api/auto', tags=['운영'])
def auto(b: dict = Json):                                        # 자동 수집 켜기/끄기
    collector.start() if b.get('on') else collector.stop()
    return J({'capturing': collector.running})


@app.post('/api/timer', tags=['운영'])
def timer(b: dict = Json):                                       # 타이머 켜기/취소 (인강 틀어 놓고 자리 비울 때)
    if b.get('cancel'):
        return J(collector.cancel_timer())
    return J(collector.set_timer(float(b['duration_min'])))


@app.post('/api/screenshot', tags=['운영'])
def screenshot(b: dict = Json):                                  # 영역 지정용 전체 화면 (몇 초 뒤 촬영)
    time.sleep(min(10, float(b.get('delay', 3))))
    shot = screen.grab()                                         # 주 모니터 전체 (mss, 10-12)
    shot.save(config.DATA / 'screen.png')
    return J({'width': shot.width, 'height': shot.height})


@app.post('/api/region', tags=['운영'])
def region(b: dict = Json):                                      # 운영 화면에서 드래그한 영역 저장 (null = 화면 전체)
    cfg = config.load()
    cfg['region'] = [int(v) for v in b['region']] if b.get('region') else None
    config.save(cfg)
    return J({'region': cfg['region']})


@app.post('/api/region/select', tags=['운영'])
def region_select(b: dict = Json):                               # (예비) 별도 창 방식
    subprocess.Popen([sys.executable, str(BASE / 'select_region.py')], cwd=str(BASE))
    return J({'ok': True})


@app.post('/api/cell/{cid}', tags=['운영'])
def edit_cell(cid: int, b: dict = Json):                         # 운영자 직접 수정 → '직접 수정' 표시
    fields = {k: b[k] for k in ('code', 'title', 'status', 'kind', 'say') if k in b}
    if 'code' in fields:
        fields['review'] = None if pipeline.syntax_ok(fields['code']) else '문법 검사 통과 못 함'
        fields['fixed_by'] = 'manual'                            # 다시 교정(refix)이 덮어쓰지 않게
        if fields['review'] is None:
            pipeline.drop_review_frame(cid)                      # 검수 끝 → 화면 저장을 껐으면 검수용 화면 파일 삭제 (10-12)
    db.update_cell(cid, **fields)
    return J(db.get(cid))


@app.delete('/api/cell/{cid}', tags=['운영'])
def delete_cell(cid: int):
    pipeline.drop_review_frame(cid)                              # 화면 저장을 껐으면 검수용 화면 파일도 삭제 (10-12)
    db.delete_cell(cid)
    return J({'ok': True})


@app.post('/api/refix', tags=['운영'])
def refix(b: dict = Json):                                       # 키 등록 뒤 기존 셀 LLM 교정
    return J({'queued': pipeline.refix(), 'llm': llm.available()})


@app.post('/api/class', tags=['운영'])
def start_class(b: dict = Json):                                 # [새 수업 시작] — 이후 저장 셀은 새 수업 소속, 짝짓기도 새 수업 안에서만
    name = str(b.get('name') or '').strip() or f'수업 {len(db.classes()) + 1}'
    cid = db.start_class(name)
    return J({'ok': True, 'id': cid, 'name': name})


@app.get('/api/classes', tags=['운영'])
def list_classes():
    return J(db.classes())


@app.post('/api/reset', tags=['운영'])
def reset(b: dict = Json):                                       # 셀 전체 삭제
    db.reset()
    return J({'ok': True})


if __name__ == '__main__':
    port = config.load()['port']
    engine = config.load().get('ocr_engine', 'tesseract')
    print(f'글자 읽기: {engine}' + (' (패들 모델 불러오는 중 — 10~20초)' if engine in ('paddle', 'hybrid') else ''))
    if engine in ('paddle', 'hybrid'):                             # 첫 수집 화면이 모델 불러오기로 밀리지 않게 미리 불러 둠
        import threading
        import ocr
        threading.Thread(target=ocr._paddle, daemon=True).start()
    print(f'수강생 웹 화면: http://localhost:{port}/home')
    print(f'API 문서: http://localhost:{port}/docs')
    print(f'코드 따라잡기 서버: http://localhost:{port}/admin  (LLM {llm.model_name() + " 사용" if llm.available() else "없음 — 규칙 기반, 키등록.bat으로 키 등록"})')
    uvicorn.run(app, host='127.0.0.1', port=port, log_level='warning')
