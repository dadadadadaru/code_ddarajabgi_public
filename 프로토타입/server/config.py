"""서버 설정 — 값은 config.json으로 덮어쓸 수 있다 (영역 지정 결과도 여기에 저장)."""
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / 'data'
DATA.mkdir(exist_ok=True)
DB_PATH = DATA / 'cells.db'
FRAMES = DATA / 'frames'
FRAMES.mkdir(exist_ok=True)
CONFIG_PATH = DATA / 'config.json'

DEFAULTS = {
    'port': 8765,
    'tesseract': r'C:\Program Files\Tesseract-OCR\tesseract.exe',
    'region': None,               # [left, top, right, bottom] 실제 화면 픽셀
    'interval_sec': 0.5,          # 캡처 간격
    'stable_sec': 2.0,            # 바뀐 뒤 이 시간 동안 그대로면 처리
    'change_threshold': 2.0,      # 화면 변화 판정 (축소 흑백 평균 차이)
    'llm_provider': 'gemini',     # 'gemini'(무료 등급, GOOGLE_API_KEY) 또는 'anthropic'(ANTHROPIC_API_KEY)
    'gemini_model': 'gemini-3.8-flash',  # LangChain ChatGoogleGenerativeAI 모델
    'model': 'claude-opus-5',     # LangChain ChatAnthropic 모델 (llm_provider가 anthropic일 때)
    'llm_rpm': 8,                 # LLM 분당 최대 호출 수 (무료 등급 한도보다 낮게)
    'lock_latest_copy': True,     # 가장 최근 셀은 강사가 다음 셀로 넘어간 뒤 복사 가능
    'match_threshold': 0.55,      # 셀 매칭(같은 셀인지) 유사도
    'fix_min_ratio': 0.8,         # LLM 교정 결과가 원문과 이 비율 이상 같아야 채택
    'notebook_app': 'auto',       # 강사 화면 종류: 'auto'(화면 모양으로 판단) / 'colab' / 'jupyter'
    'ocr_engine': 'tesseract',    # 글자 읽기: 'tesseract'(빠름, 1장 약 0.7초) / 'paddle'(한글 주석에 강함, 약 1.6초 — 기능기준표 2-3절)
    'paddle_det': 'PP-OCRv5_mobile_det',          # 패들 글자 위치 찾기 모델
    'paddle_rec': 'korean_PP-OCRv5_mobile_rec',   # 패들 글자 읽기 모델 (한국어 — 이름을 직접 지정해야 한국어 모델이 쓰임)
}


def load():
    cfg = dict(DEFAULTS)
    if CONFIG_PATH.exists():
        cfg.update(json.loads(CONFIG_PATH.read_text(encoding='utf-8')))
    return cfg


def save(cfg):
    CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding='utf-8')
