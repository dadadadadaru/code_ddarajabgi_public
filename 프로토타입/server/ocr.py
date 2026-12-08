"""강의 화면 이미지 → 코랩 셀 목록.
- 테서랙트 OCR로 글자와 위치(좌표)를 받는다.
- 코랩은 셀마다 줄번호가 1부터 다시 시작한다 → 줄번호 1이 나오면 새 셀.
- 들여쓰기는 LLM이 추측하지 않도록 좌표로 계산한다 (글자 폭으로 나눠 공백 칸 수).
- 줄번호가 없는 줄은 셀 출력(참고용)으로 본다. 실행번호 [n]이 붙었거나 출력이 있으면 '완성'."""
import keyword
import os
import re
import statistics
import threading
import unicodedata

import numpy as np
import pytesseract
from PIL import Image, ImageOps

import config
import layout

pytesseract.pytesseract.tesseract_cmd = config.load()['tesseract']
EXEC = re.compile(r'^\[\s*(\d*)\s*\]$')
LINE_NO = re.compile(r'^(\d{1,3})(.*)$')
PLACEHOLDER = ('코딩을 시작하거나', '시작하거나', 'AI로 코드를 생성')
# 코랩 빈 셀 안내·알림창 문구 (OCR이 깨져도 걸리도록 짧은 조각으로)
NOISE = re.compile(r'시작하거나|코드를\s*생성|생성하세요|실행\s*취소|수정\s*메뉴|Ctrl\s*\+\s*M')
PLACEHOLDER_TEXT = '코딩을시작하거나AI로코드를생성하세요.'   # 코랩 빈 셀 안내 문구 (OCR이 깨뜨려도 닮았으면 걸러냄)


def is_noise(text):
    """빈 셀 안내 문구·알림창 줄인지 — 정확한 조각이 있거나, 안내 문구와 절반 이상 닮았으면"""
    if NOISE.search(text):
        return True
    t = re.sub(r'\s+', '', text)
    if len(t) < 8:
        return False
    import difflib
    return difflib.SequenceMatcher(None, t, PLACEHOLDER_TEXT).ratio() >= 0.5
FAR_GAP = 8                       # 한 줄 안 글자 간격이 글자 높이의 이 배수보다 크면 다른 창 글자로 보고 뒤를 버림
QUOTES = str.maketrans({'“': '"', '”': '"', '‘': "'", '’': "'", '`': "'"})
KW_DEF = re.compile(r'^(\s*)(def|class)(?=[A-Za-z_]\w*\s*[(:])')
KW_LEAD = re.compile(r'^(\s*)(return|import|from|for|while|if|elif|with|assert|raise|yield|lambda)(?=[A-Za-z])')
ASSIGN = re.compile(r'^\s*[\w.]+\s*=[^=]')
SPACE_GLYPHS = str.maketrans({'·': ' ', '°': ' ', '•': ' ', 'ㆍ': ' '})   # 코랩 공백 표시 점
HANGUL = re.compile('[가-힣]')


def is_line_no(text):
    """코랩 줄번호 후보 토큰인지 — 숫자 뒤에 한글이 붙은 것(1주차, 2025년)은 제외"""
    m = LINE_NO.match(text)
    return bool(m) and int(m.group(1)) > 0 and not (m.group(2) and HANGUL.match(m.group(2)[0]))   # 코랩 줄번호에 0은 없음


def list_marker(text):
    """PPT 번호 목록 표시(1.  2)) — 코랩 줄번호도 가끔 '3.'으로 읽혀 열 전체의 비율로 판단한다"""
    m = LINE_NO.match(text)
    return bool(m) and m.group(2)[:1] in ('.', ')')


def code_like(line):
    """파이썬 코드 줄처럼 보이는지 — 주석·셸 명령이거나 영문이 들어 있으면 코드로 본다 (한글만 있는 목록 줄은 아님)"""
    s = line.strip()
    return s.startswith(('#', '!', '%')) or bool(re.search('[A-Za-z]', s))


def clean_code(line):
    """OCR이 자주 틀리는 것만 규칙으로 고친다 (나머지는 LLM 교정·사람 검수)"""
    line = line.translate(QUOTES)
    line = re.sub(r'(?<![\w"])""(?=\w)', '"', line)                # (""sample → ("sample
    line = re.sub(r'(?<=\d)[@O](?=\d|\b|\))', '0', line)           # 4@ → 40
    line = re.sub(r"^(\s*)[.,'`](?=\s)\s*", r'\1', line)            # 줄 앞 부스러기 점
    line = KW_DEF.sub(r'\1\2 ', line)                               # defdouble( → def double(
    if not ASSIGN.match(line):
        line = KW_LEAD.sub(r'\1\2 ', line)                          # fromlangchain → from langchain
    return line


def prepare(img):
    img = img.convert('RGB')
    scale = 1
    if img.width < 1600:
        scale = min(3, -(-1600 // img.width))
        img = img.resize((img.width * scale, img.height * scale), Image.LANCZOS)
    g = ImageOps.grayscale(img)
    if sum(g.resize((64, 64)).getdata()) / 4096 < 110:           # 어두운 테마면 반전
        g = ImageOps.invert(g)
    return ImageOps.autocontrast(g), scale


def words_by_line(img, original=None, scale=1):
    """글자와 좌표 → 줄마다 단어 목록 [[{text, left, top, width, height}]] (좌표는 prepare()로 키운 이미지 기준).
    엔진은 config.json의 ocr_engine: 'tesseract'(기본) / 'paddle'(한글 주석에 강함, 09-29 비교 — 기능기준표 2-3절)"""
    engine = config.load().get('ocr_engine', 'tesseract') if original is not None else 'tesseract'
    if engine == 'paddle':
        rows = _paddle_words(original, scale)
        return _snap_to_ink(rows, np.asarray(img)) if _ink_snap() else rows
    if engine == 'hybrid':                                         # 글자는 패들, 줄 위치·들여쓰기는 테서랙트
        return _merge_rows(_tesseract_words(img), _paddle_words(original, scale, by_row_center=False))
    return _tesseract_words(img)


def _tesseract_words(img):
    d = pytesseract.image_to_data(img, lang='eng+kor', config='--psm 6', output_type=pytesseract.Output.DICT)
    lines = {}
    for i, t in enumerate(d['text']):
        t = t.strip()
        if not t or float(d['conf'][i]) < 0:
            continue
        key = (d['block_num'][i], d['par_num'][i], d['line_num'][i])
        lines.setdefault(key, []).append(dict(text=t, left=d['left'][i], top=d['top'][i],
                                              width=d['width'][i], height=d['height'][i]))
    out = [sorted(ws, key=lambda w: w['left']) for ws in lines.values()]
    return sorted(out, key=lambda ws: min(w['top'] for w in ws))


# ── PaddleOCR (ocr_engine = 'paddle') ─────────────────────────────────────────
# 패들은 줄마다 글자와 '조각'(글자 종류별로 나뉜 덩어리) 좌표를 준다 → 테서랙트와 같은 '공백으로 나눈 단어' 모양으로 바꾼다.
# 주의: 인식 모델 이름을 직접 지정해야 한국어 모델이 쓰인다 (lang='korean'만 주면 검출 모델 지정 시 무시되고 중국어 모델 → 한글 못 읽고 느림)
PADDLE_H_RATIO = 0.6       # 패들 검출 상자 높이 → 글자 높이 (상자가 위아래로 넓음. 09-27 화면 6장: 0.60~0.63)
KEYWORDS = set(keyword.kwlist)
_paddle_ocr = None
_paddle_lock = threading.Lock()


def _paddle():
    global _paddle_ocr
    if _paddle_ocr is None:
        os.environ.setdefault('PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK', 'True')   # 시작할 때 모델 서버 연결 확인 생략
        from paddleocr import PaddleOCR
        cfg = config.load()
        # 설정 paddle_rec_dir: 직접 학습한 인식 모델 폴더(10-07 코랩 화면 미세조정 모델) — 없으면 공식 모델
        rec_dir = {'text_recognition_model_dir': cfg['paddle_rec_dir']} if cfg.get('paddle_rec_dir') else {}
        _paddle_ocr = PaddleOCR(text_detection_model_name=cfg.get('paddle_det', 'PP-OCRv5_mobile_det'),
                                text_recognition_model_name=cfg.get('paddle_rec', 'korean_PP-OCRv5_mobile_rec'), **rec_dir,
                                use_doc_orientation_classify=False, use_doc_unwarping=False,
                                use_textline_orientation=False, return_word_box=True, enable_mkldnn=True)
    return _paddle_ocr


def _wide(ch):
    """고정폭 글꼴에서 두 칸을 차지하는 글자 (한글·한자·전각)"""
    return unicodedata.east_asian_width(ch) in ('W', 'F')


def _paddle_tokens(text_pieces):
    """패들 한 줄의 조각들 [(글자, x1, x2)] → 공백으로 나눈 단어 [(글자, 왼쪽, 오른쪽)].
    조각 폭을 글자 칸 수(한글 2칸)대로 나눠 글자마다 위치를 정하고, 공백은 패들 글자를 그대로 따른다.
    (좌표로 공백을 다시 판단해 봤으나 패들 조각 상자는 붙은 글자 사이에도 틈이 있고, 진짜·가짜 공백 조각 폭이
     둘 다 0.2~0.5칸이라 가를 수 없었음 — 09-29 시험에서 오히려 오류 증가)
    쪼개진 두 단어를 붙이면 파이썬 예약어가 되는 경우만 붙인다 ('impor t' → 'import', 'fr om' → 'from')."""
    out, cur = [], None
    for t, x1, x2 in text_pieces:
        cells = sum(2 if _wide(c) else 1 for c in t) or 1
        pos = x1
        for c in t:
            w = (x2 - x1) * (2 if _wide(c) else 1) / cells
            if c.isspace():
                if cur is not None:
                    out.append(cur)
                cur = None
            elif cur is None:
                cur = [c, pos, pos + w]
            else:
                cur[0] += c
                cur[2] = pos + w
            pos += w
    if cur is not None:
        out.append(cur)
    merged = []
    for tok in out:
        if merged and merged[-1][0] + tok[0] in KEYWORDS and merged[-1][0] not in KEYWORDS and tok[0] not in KEYWORDS:
            merged[-1] = [merged[-1][0] + tok[0], merged[-1][1], tok[2]]
        else:
            merged.append(tok)
    return merged


def _paddle_words(original, scale, by_row_center=True):
    # 설정 paddle_upscale(기본 1): 패들에 넣기 전에 화면을 이만큼 키워 읽고, 좌표는 원래 크기로 되돌림 (10-07 시험 —
    # 글자 높이가 17픽셀 정도로 작은 화면에서 확대하면 인식이 나아지는지)
    up = float(config.load().get('paddle_upscale', 1))
    if up != 1:
        original = original.resize((int(original.width * up), int(original.height * up)), Image.LANCZOS)
        scale = scale / up
    im = np.asarray(original.convert('RGB'))[:, :, ::-1].copy()   # 패들은 BGR
    with _paddle_lock:                                             # 수집 스레드·학생 요청이 동시에 부르지 않게
        r = _paddle().predict(im)[0].json['res']
    items = []
    for box, pieces in zip(r['rec_boxes'], zip(r['text_word'], r['text_word_boxes'])):
        x1, y1, x2, y2 = box
        cy, h = (y1 + y2) / 2 * scale, (y2 - y1) * scale * PADDLE_H_RATIO
        for t, a, b in _paddle_tokens([(w, wb[0], wb[2]) for w, wb in zip(*pieces)]):
            items.append(dict(text=t, left=int(round(a * scale)), top=int(round(cy - h / 2)),
                              width=max(1, int(round((b - a) * scale))), height=max(1, int(round(h))), cy=cy))
    items.sort(key=lambda w: w['cy'])
    rows = []
    # 패들은 줄번호와 코드를 다른 상자로 줌 → 세로 중심이 가까우면 같은 줄.
    # 줄의 '가운데 높이'와 비교한다 (10-01: 바로 앞 상자와만 비교하면 키 큰 실행 괄호 [27]·아이콘을 사다리 삼아
    # 두 코드 줄이 한 줄로 이어져 'X_train, model2.fit( y_train,'처럼 섞이던 문제)
    unit_h = statistics.median(w['height'] for w in items) if items else 0
    # (혼합 방식은 예전 묶기 그대로 — 바꾸면 혼합의 글자 오류율이 4.6%→6.2%로 나빠졌음)
    for w in items:
        near = (abs(statistics.median(x['cy'] for x in rows[-1]) - w['cy']) <= unit_h * 0.6 if by_row_center
                else abs(rows[-1][-1]['cy'] - w['cy']) <= w['height'] * 0.6) if rows else False
        if near:
            rows[-1].append(w)
        else:
            rows.append([w])
    return [[{k: v for k, v in w.items() if k != 'cy'} for w in sorted(r, key=lambda w: w['left'])] for r in rows]


INK = 160                  # 이보다 어두우면 글자 잉크 (밝은 테마·autocontrast 뒤. 코드 글자 ≤ 약 110, 선택 영역 배경 ≈ 200)


SNAP_HASH = False          # 잉크로 빠진 '#'·'#' 뒤 공백 되살리기 — 10-01 시험에서 주석 오류율 5.7%→10.4%로 나빠져 끔


def _ink_snap():
    """패들 단어 좌표를 실제 잉크에 맞출지 (config.json paddle_ink_snap, 기본 켬 — 끄면 09-29 패들 그대로)"""
    return config.load().get('paddle_ink_snap', True)


def _unglue_line_number(ws, ink, cw):
    """패들이 줄번호와 코드를 한 상자로 읽은 줄('19 # 정답…'): 줄번호와 코드 사이 넓은 여백을 공백 한 칸으로 쳐서
    글자 위치를 나눠 추정하므로 코드 단어들이 약 2칸 왼쪽으로 몰린다 → 줄번호 잉크 뒤 1칸 넘는 틈 다음의 첫 잉크를
    코드 시작으로 보고, 같은 상자였던 단어들(사이 틈이 3칸 넘으면 다른 상자)을 그 시작~상자 끝 사이로 다시 펼친다 (10-01)"""
    i = next((k for k, w in enumerate(ws[:3]) if re.fullmatch(r'\d{1,3}', w['text'])), None)   # 앞에 실행 괄호 [25]가 올 수 있음
    if i is None or i + 1 >= len(ws):
        return ws
    end = i + 2
    while end < len(ws) and ws[end]['left'] - (ws[end - 1]['left'] + ws[end - 1]['width']) <= cw * 3:
        end += 1
    n0 = ws[i]
    x = max(0, int(n0['left']))
    while x < len(ink) and not ink[x]:                             # 줄번호 잉크 시작
        x += 1
    gap = 0
    while x < len(ink) and gap <= cw:                              # 줄번호 잉크 끝 (1칸 넘는 틈이 나올 때까지)
        gap = 0 if ink[x] else gap + 1
        x += 1
    while x < len(ink) and not ink[x]:                             # 코드 첫 잉크
        x += 1
    a, b = ws[i + 1]['left'], ws[end - 1]['left'] + ws[end - 1]['width']
    # 추정한 코드 시작보다 실제 잉크가 1칸 넘게 오른쪽일 때만 (붙여 읽은 경우) — 4칸 넘게 차이 나면 다른 것으로 보고 손대지 않음
    if x >= len(ink) or not (a + cw < x < min(b - cw, a + cw * 4)):
        return ws
    k = (b - x) / max(1, b - a)
    out = list(ws[:i]) + [dict(n0, width=max(1, min(n0['width'], int(x - gap - n0['left']))))]
    for w in ws[i + 1:end]:
        out.append(dict(w, left=int(x + (w['left'] - a) * k), width=max(1, int(w['width'] * k))))
    return out + ws[end:]


def _snap_to_ink(rows, gray):
    """패들 단어 좌표를 화면의 실제 글자 잉크에 맞춘다 (10-01).
    패들 단어 위치는 줄 조각 폭을 글자 수로 나눈 '추정'이라 줄 시작이 좌우로 흔들림(0칸 줄들이 약 0.6칸 폭에 퍼짐)
    → 단어마다 이웃 단어와의 중간 지점 사이에서 잉크가 처음·마지막으로 나오는 세로줄로 왼쪽·오른쪽을 다시 잡는다
    (코드 글꼴이 고정폭이라 테서랙트처럼 '잉크만 감싼 상자'가 되면 기존 글자 폭·0칸 규칙을 그대로 쓸 수 있음).
    패들이 '#'을 빠뜨린 한글 주석: 단어 앞에 따로 떨어진 1칸짜리 잉크 덩어리가 있으면 '#'을 되살리고,
    '#한글'로 붙여 읽었는데 '#' 뒤에 1칸 틈이 있으면 '#'과 나머지로 나눈다 (공백 복원)."""
    H, W = gray.shape
    out = []
    for ws in rows:
        if not ws:
            continue
        top = max(0, min(w['top'] for w in ws))
        bot = min(H, max(w['top'] + w['height'] for w in ws))
        if bot - top < 3:
            out.append(ws)
            continue
        ink = (gray[top:bot] < INK).any(axis=0)
        h = statistics.median(w['height'] for w in ws)
        # 줄 위아래로 길게 이어진 세로선(선택된 셀의 파란 테두리 등)은 글자가 아님 — 글자는 줄 높이를 넘지 않는다
        # (10-01: 텍스트 셀 첫 단어가 테두리선에 붙어 셀 밖으로 빠지던 문제)
        ext = int(h * 0.8)
        if top - ext >= 0 and bot + ext <= H:
            above = (gray[top - ext:top] < INK).mean(axis=0) > 0.9
            below = (gray[bot:bot + ext] < INK).mean(axis=0) > 0.9
            ink &= ~(above & below)
        asc = [w['width'] / len(w['text']) for w in ws if w['text'].isascii() and len(w['text']) >= 3]
        cw = statistics.median(asc) if asc else h * 0.55
        ws = _unglue_line_number(ws, ink, cw)
        row = []
        for i, w in enumerate(ws):
            L0, R0 = w['left'], w['left'] + w['width']
            lo = int((ws[i - 1]['left'] + ws[i - 1]['width'] + L0) / 2) if i else int(L0 - 2 * cw)
            hi = int((R0 + ws[i + 1]['left']) / 2) if i + 1 < len(ws) else int(R0 + 2 * cw)
            lo, hi = max(0, lo), min(W, hi)
            cols = np.nonzero(ink[lo:hi])[0] + lo if hi > lo else []
            if len(cols) == 0 or abs(cols[0] - L0) > 2 * cw:
                row.append(w)
                continue
            # 잉크 덩어리 (틈이 0.6칸 넘으면 나눔)
            runs, s = [], cols[0]
            for a, b in zip(cols, cols[1:]):
                if b - a > cw * 0.6:
                    runs.append((s, a + 1))
                    s = b
            runs.append((s, cols[-1] + 1))
            t = w['text']
            first_small = len(runs) >= 2 and runs[0][1] - runs[0][0] <= cw * 1.3
            after_hash = bool(row) and row[-1]['text'].endswith('#')   # 바로 앞 단어가 '#' → 그 '#'의 잉크가 창에 걸린 것
            if SNAP_HASH and first_small and HANGUL.match(t[0]) and not after_hash:                    # '#' 빠뜨림: [#] [한글…]
                row.append(dict(w, text='#', left=int(runs[0][0]), width=int(runs[0][1] - runs[0][0])))
                runs = runs[1:]
            elif SNAP_HASH and first_small and t.startswith('#') and len(t) > 1 and HANGUL.match(t[1]):   # '#한글' → '#' '한글'
                row.append(dict(w, text='#', left=int(runs[0][0]), width=int(runs[0][1] - runs[0][0])))
                runs, t = runs[1:], t[1:]
            row.append(dict(w, text=t, left=int(runs[0][0]), width=max(1, int(runs[-1][1] - runs[0][0]))))
        out.append(row)
    return out


# ── 혼합 (ocr_engine = 'hybrid', 09-29) ────────────────────────────────────────
# 패들은 한글 주석을 훨씬 잘 읽지만(오류율 14.1%→5.6%) 좌표가 조각 단위라 줄 시작 위치가 흔들려 들여쓰기가 약하고,
# 테서랙트는 글자는 약해도 단어 좌표가 정확해 들여쓰기가 강함 → 같은 높이의 줄끼리 짝지어 글자는 패들, 시작 위치는 테서랙트.
def _cy1(w):
    return w['top'] + w['height'] / 2


def _merge_rows(t_rows, p_rows):
    """패들 줄마다 같은 높이의 테서랙트 단어를 모아, 글자가 닮고 위치가 가까운 단어 쌍들의 위치 차이(중앙값)만큼
    패들 줄 전체를 옮긴다 → 글자는 패들, 위치는 테서랙트. (테서랙트의 '줄'은 높이가 다른 조각이 섞이기도 해서
    줄 단위가 아니라 단어 단위로 짝지음 — 첫 단어끼리 맞추면 실행 괄호 [27]·줄번호에 맞춰져 들여쓰기가 망가졌음)
    테서랙트가 본 '#'을 패들이 빠뜨렸으면 되살리고, 패들이 못 읽은 테서랙트 단어만 있는 줄은 테서랙트 그대로 둔다."""
    import difflib
    t_words = [w for ws in t_rows for w in ws]
    taken = set()
    out = []
    for pw in p_rows:
        h = statistics.median(w['height'] for w in pw)
        cy = statistics.median(_cy1(w) for w in pw)
        near = [k for k, w in enumerate(t_words) if abs(_cy1(w) - cy) <= h * 0.6]
        taken.update(near)
        shifts = []
        for p in pw:
            for k in near:
                t = t_words[k]
                if abs(t['left'] - p['left']) <= h * 2 and difflib.SequenceMatcher(None, t['text'], p['text']).ratio() >= 0.6:
                    shifts.append(t['left'] - p['left'])
        if not shifts:
            # 글자가 닮은 쌍이 없음 (한글 주석: 테서랙트가 엉터리로 읽음) → 패들 첫 코드 단어(줄번호 제외)를
            # 가장 가까운 테서랙트 단어(1.5칸 안) 위치에 맞춤. 안 하면 패들 위치 흔들림 그대로 → 0칸 주석이 +1~2칸
            num = lambda w: re.fullmatch(r'\d{1,3}', w['text'])
            p0 = next((p for p in pw if not num(p)), None)
            cands = [t_words[k] for k in near if not num(t_words[k])]
            if p0 is not None and cands:
                t0 = min(cands, key=lambda t: abs(t['left'] - p0['left']))
                if abs(t0['left'] - p0['left']) <= h * 1.5:
                    shifts = [t0['left'] - p0['left']]
        shift = statistics.median(shifts) if shifts else 0
        row = []
        for p in pw:
            q = dict(p)
            q['left'] = int(round(p['left'] + shift))
            row.append(q)
        # 테서랙트가 본 '#'(단독 또는 '#'으로 시작)을 패들이 빠뜨림 → 그 자리에 '#' (패들은 '#'·'#' 뒤 공백을 자주 빠뜨림)
        for k in near:
            t = t_words[k]
            if t['text'].startswith('#') and not any(abs(q['left'] - t['left']) <= h * 0.8 and q['text'].startswith('#') for q in row):
                nxt = min((q for q in row if q['left'] >= t['left'] - h * 0.5), key=lambda q: q['left'], default=None)
                if nxt is not None and nxt['left'] - t['left'] <= h * 2 and not nxt['text'].startswith('#'):
                    row.append(dict(t, text='#', width=max(1, int(h * 0.5))))
        out.append(sorted(row, key=lambda w: w['left']))
    # 패들이 줄 자체를 못 읽은 곳: 테서랙트 단어 중 어느 패들 줄 높이에도 안 걸린 것들 → 테서랙트 줄 그대로
    for ws in t_rows:
        rest = [w for w in ws if t_words.index(w) not in taken]
        if rest:
            out.append(rest)
    return sorted(out, key=lambda ws: min(w['top'] for w in ws))


OVERLAY_WIN = 60                     # 겹친 창 찾기: 이 크기(픽셀) 칸의 60% 넘게 중간 밝기면 다른 창의 바탕
CHAT_TIME = re.compile(r'^(오전|오후)\s*\d{1,2}:\d{2}$')


POPUP_GRAY = (239, 247)              # 코랩 함수 설명·인자 힌트 팝업의 바탕 (≈242). 셀 바탕 254, 텍스트 셀 도구 막대 249


def _popup_mask(g, lines):
    """코랩 편집기 팝업(함수 설명·인자 힌트, 10-06): 연회색(≈242) 바탕의 넓은 상자 → 그 안 글자는 셀 글자가 아님
    (SGD( 설명 팝업의 'ema_momentum=0.99, …'가 셀 #12로, np.reshape 인자 힌트 '2/2 bool | None …'이 #33에 들어감).
    60×60 칸의 60% 넘게 이 밝기인 곳이 세로 2.5줄·가로 12글자 높이 이상 이어진 덩어리 (왼쪽 회색 여백·스크롤 막대는 좁아서 빠짐)"""
    H, W = g.shape
    band = ((g >= POPUP_GRAY[0]) & (g <= POPUP_GRAY[1])).astype(np.int32)
    ii = np.pad(band.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    k = OVERLAY_WIN // 2
    ya, yb = np.clip(np.arange(H) - k, 0, H), np.clip(np.arange(H) + k, 0, H)
    xa, xb = np.clip(np.arange(W) - k, 0, W), np.clip(np.arange(W) + k, 0, W)
    s = ii[yb][:, xb] - ii[ya][:, xb] - ii[yb][:, xa] + ii[ya][:, xa]
    m = s > 0.6 * (yb - ya)[:, None] * (xb - xa)[None, :]
    if not m.any():
        return m
    from scipy import ndimage
    unit = statistics.median(w['height'] for ws in lines for w in ws) if lines else 20
    lab, n = ndimage.label(m)
    keep = np.zeros(n + 1, dtype=bool)
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        keep[i] = sl[0].stop - sl[0].start >= unit * 2.5 and sl[1].stop - sl[1].start >= unit * 12
    m = keep[lab]
    if m.any():                                                    # 칸 평균으로 줄어든 가장자리만 조금 넓힘 (15픽셀이면 팝업 바로 아래 코드 줄까지 지워짐)
        m = ndimage.binary_dilation(m, iterations=6)
    return m


def _drop_overlay(lines, gray):
    """코드 셀 위에 겹쳐 뜬 다른 창(카카오톡 채팅창 등)의 글자를 뺀다 (10-02: 채팅의 '오전 10:26'·말풍선 속 코드 주석이
    셀 #10에 들어감). 코랩 셀·출력은 흰 바탕(밝기 238 넘음)이고 글자는 어두움 → 넓은 영역(60×60)이 통째로 중간 밝기(150~238)인
    곳 = 다른 창의 바탕(채팅창 하늘색 ≈ 202). 한 줄 높이의 선택 표시·표 머리 회색은 60픽셀 높이를 못 채워 걸리지 않음.
    채팅 시각('오전 10:26')만 따로 있는 글자도 뺌"""
    g = gray.astype(np.int32)
    H, W = g.shape
    mid = ((g >= 150) & (g <= 238)).astype(np.int32)
    ii = np.pad(mid.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    k = OVERLAY_WIN // 2
    ya, yb = np.clip(np.arange(H) - k, 0, H), np.clip(np.arange(H) + k, 0, H)
    xa, xb = np.clip(np.arange(W) - k, 0, W), np.clip(np.arange(W) + k, 0, W)
    s = ii[yb][:, xb] - ii[ya][:, xb] - ii[yb][:, xa] + ii[ya][:, xa]
    over = s > 0.6 * (yb - ya)[:, None] * (xb - xa)[None, :]
    # 다른 창으로 볼 덩어리만 남김: 가로·세로 150픽셀 이상이고 화면 왼쪽 35%에 걸치지 않음
    # (여러 줄을 마우스로 선택한 파란 영역은 코드 줄 시작부터 칠해져 왼쪽에 걸침 — 09-27 화면에서 print 3줄이 빠지던 문제)
    if over.any():
        from scipy import ndimage
        lab, n = ndimage.label(over)
        keep = np.zeros(n + 1, dtype=bool)
        for i, sl in enumerate(ndimage.find_objects(lab), 1):
            h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            keep[i] = h >= 150 and w >= 150 and sl[1].start > W * 0.35
        over = keep[lab]
    over = over | _popup_mask(g, lines)
    out = []
    for ws in lines:
        keep = [w for w in ws if not CHAT_TIME.match(w['text']) and not over[min(H - 1, max(0, w['top'] + w['height'] // 2)),
                                                                          min(W - 1, max(0, w['left'] + w['width'] // 2))]]
        if keep:
            out.append(keep)
    return out


def parse(image):
    """이미지 → {'kind': 'code'|'other', 'cells': [...]}
    1) 셀 왼쪽 대괄호 [ ](메인)·테두리 상자(보조)로 셀을 나눈다 (layout.py)
    2) 괄호가 하나도 안 보이는 화면(수집 영역에 괄호가 빠짐 등)만 줄번호로 나눈다"""
    img, scale = prepare(image)
    lines = words_by_line(img, image, scale)
    gray = np.asarray(img)
    lines = _drop_overlay(lines, gray)                             # 셀 위에 겹친 메신저 창 글자 빼기 (10-02)
    if not lines:
        return {'kind': 'other', 'cells': []}
    unit = statistics.median(w['height'] for ws in lines for w in ws)
    lay = layout.detect(gray, unit)
    app = config.load().get('notebook_app', 'auto')                # 'auto' | 'colab' | 'jupyter'
    if app == 'jupyter' or (app == 'auto' and _looks_jupyter(gray, lay)):
        jl = _jupyter_layout(gray, unit, need_colon=(app != 'jupyter'))
        if jl['brackets'] or (app == 'jupyter' and jl['boxes']):   # 자동 판단일 땐 주피터 표시 [n]: 를 하나라도 읽었을 때만
            return _parse_layout(gray, lines, jl)
    if lay['brackets'] or lay['boxes']:
        return _parse_layout(gray, lines, lay)
    return _parse_line_numbers(img, lines)


PROMPT = re.compile(r'\[([0-9*]*?)(?:\]|1)?:|\[([0-9*]*)\]')   # [12]: / ']'를 '1'로 읽은 [121: / 콜론 빠진 [12] (주피터로 지정했을 때만)


def _read_prompt(crop, need_colon=True):
    """주피터 셀 표시 [12]: 를 읽는다 → '12' / ''(실행 전 [ ]:) / '*'(실행 중) / None(표시 없음).
    반투명 연회색이라 한 번 읽기로는 자주 틀림 ([11]→[22], [21]→[211) → 확대 방식 3가지로 읽어 다수결"""
    crop = crop.copy()
    page = int(np.bincount(crop.ravel()).argmax())
    bar = (np.abs(crop.astype(np.int16) - page) >= 40).mean(0) >= 0.9
    crop[:, bar] = page                                            # 선택된 셀의 세로 막대는 지움 ('['로 읽힘)
    base = ImageOps.autocontrast(Image.fromarray(crop))
    big = base.resize((base.width * 3, base.height * 3), Image.LANCZOS)
    ims = (base.resize((base.width * 2, base.height * 2), Image.LANCZOS),
           big.point(lambda v: 0 if v < 160 else 255),
           ImageOps.expand(big, 20, fill=255))
    votes = []
    for im in ims:
        t = pytesseract.image_to_string(im, config='--psm 7 -c tessedit_char_whitelist=In[]0123456789*:').replace(' ', '')
        m = PROMPT.search(t)
        if m:
            if m.group(1) is not None:
                votes.append(m.group(1))
            elif not need_colon:                                   # 코랩 [29] 는 콜론이 없음 → 자동 판단에선 주피터 표시로 안 봄
                votes.append(m.group(2))
    if not votes:
        return None
    return max(votes, key=lambda v: (votes.count(v), -votes.index(v)))


def _looks_jupyter(gray, lay):
    """주피터 화면인지: 코랩 괄호가 안 보이거나(주피터랩 밝은 테마는 표시가 반투명이라 괄호로 안 잡힘),
    괄호 바로 뒤에 콜론이 붙음 ([3]: — 코랩은 [3])"""
    brs = lay['brackets']
    if not brs:
        return True
    return sum(layout.colon_after(gray, b) for b in brs) * 2 >= len(brs)


def _jupyter_layout(gray, unit, need_colon=True):
    """주피터 입력 칸마다 왼쪽 표시 [3]: / [ ]: / [*]: / In [3]: 를 읽어 코랩 괄호와 같은 모양으로 만든다.
    출력 왼쪽의 [3]: 는 입력 칸에 붙어 있지 않아 여기서 자연히 빠진다."""
    bxs = layout.jupyter_boxes(gray, unit)
    brs = []
    for x in bxs:
        x0, x1 = max(0, x['left'] - int(unit * 9)), max(0, x['left'] - 2)
        y0, y1 = x['top'], min(gray.shape[0], x['top'] + int(unit * 2.2))
        crop = gray[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        num = _read_prompt(crop, need_colon)
        if num is None:
            continue                                               # 표시 없는 칸 = 편집 중인 텍스트(마크다운) 셀 등
        brs.append(dict(x0=x0, y0=int(y0 + unit * 0.3), x1=x1, y1=int(y0 + unit * 1.5),
                        executed=bool(num), num=(num if num.isdigit() else '?') if num else None))
    return {'brackets': brs, 'boxes': bxs}


def _line_no_column(digit, unit):
    """줄번호 열의 x (없으면 None). 코랩 줄번호는 셀마다 1부터 다시 시작하고 0이 없다 →
    위에서부터 이어지는 번호 묶음 중 1로 시작하는 묶음(맨 위 묶음은 스크롤로 잘렸을 수 있어 2~30 시작도 인정)만 센다.
    표 행 번호(0, 1, 2 …)·df.tail()의 큰 번호는 점수 0. 번호 대부분이 '1.' 꼴이면 PPT 목록 → None."""
    def col_score(x):
        col = sorted((d for d in digit if abs(d['left'] - x) <= unit), key=lambda d: d['top'])
        score, run, top = 0, [], True
        for n in [int(LINE_NO.match(d['text']).group(1)) for d in col] + [None]:
            if run and (n is None or n <= run[-1]):
                if run[0] == 1 or (top and 1 < run[0] <= 30):
                    score += len(run)
                run, top = [], False
            if n is not None:
                run.append(n)
        return score
    if not digit:
        return None
    x = max(sorted({w['left'] for w in digit}), key=col_score)
    col = [d for d in digit if abs(d['left'] - x) <= unit]
    if sum(list_marker(d['text']) for d in col) * 2 > len(col):
        return None
    return x, col_score(x)


FAINT = 105                          # 글자 진하기가 이보다 밝으면 연한 회색(빈 셀 안내 문구). 코드 글자는 ≤ 약 91, 안내 문구 ≈ 118~120


def _ink(gray, ws):
    """토큰들의 글자 진하기: 토큰마다 가장 어두운 2% 밝기의 중앙값 (0=검정, 255=흰색)"""
    vals = [float(np.percentile(gray[w['top']:w['top'] + w['height'], w['left']:w['left'] + w['width']], 2))
            for w in ws if w['width'] > 3 and w['height'] > 3]
    return statistics.median(vals) if vals else 0.0


def _fix_line_numbers(rows, unit):
    """코드 줄의 줄번호를 화면 위치로 검사해 바로잡는다.
    줄번호는 한 줄에 1씩 늘어야 한다 → 앞 줄 번호 + (줄 간격 ÷ 한 줄 높이)와 2 넘게 어긋나면 OCR이 잘못 읽은 것
    (예: 13을 193으로 읽으면 13~192줄이 빈 줄로 채워지던 문제)"""
    if len(rows) < 2:
        return rows
    ys = [y for _, y, _ in rows]
    pitch = max(unit, statistics.median([b - a for a, b in zip(ys, ys[1:])]))   # 한 줄 높이
    idx = [round((y - ys[0]) / pitch) for y in ys]                 # 화면 위치로 본 몇 번째 줄 (0부터)
    offsets = [n - k for (n, _, _), k in zip(rows, idx)]           # 제대로 읽혔다면 모두 같은 값 (= 첫 줄 번호)
    base = max(set(offsets), key=lambda o: (offsets.count(o), -o))   # 다수결 (첫 줄이 틀려도 괜찮음)
    return [(n if abs(n - (base + k)) <= 1 else base + k, y, ws) for (n, y, ws), k in zip(rows, idx)]


def _char_width(toks, unit):
    """코드 글꼴(고정폭)의 한 글자 폭. OCR 상자는 글자 잉크만 감싸 양옆 여백이 빠진다
    → '상자 폭 = 글자 수 × 글자 폭 − 여백'의 기울기를 두 단어씩 짝지어 구한 값들의 중앙값(Theil–Sen, 이상값에 강함)
    (짧은 단어 if·>= 때문에 폭이 작게 나와 들여쓰기가 1칸씩 늘던 문제, 09-29 — 시험 화면에서 오차 평균 약 -1%)"""
    if not toks:
        return unit * 0.6
    pts = [(len(w['text']), w['width']) for w in toks[:300]]
    fallback = float(np.median([wd / n for n, wd in pts]))
    slopes = [(w2 - w1) / (n2 - n1) for k, (n1, w1) in enumerate(pts) for n2, w2 in pts[k + 1:] if n2 != n1]
    if len(slopes) < 10:
        return fallback
    slope = float(np.median(slopes))
    return slope if fallback * 0.9 <= slope <= fallback * 1.4 else fallback


_base_memo = None                    # 최근 화면에서 확실히 찾은 들여쓰기 0칸 위치 (셀 상자 왼쪽에서 몇 픽셀 — 흐린 화면은 글자 폭 추정이 ±7% 흔들려 픽셀로 기억)
_base_memo_age = [0]                 # 기억한 뒤 지난 화면 수


BLOCK_HEAD = re.compile(r'^(def|class|for|while|if|elif|else|with|try|except|finally|async|@)\b|[:;]\s*(#.*)?$')   # OCR이 ':'를 ';'로 읽기도 함


def _base_x(starts, char_w, box_left=None, texts=None, firsts=None):
    """들여쓰기 0칸 위치 = 여러 줄이 함께 시작하는 위치(가장 큰 무리의 30% 이상) 중 가장 왼쪽.
    (예전: 가장 많은 줄이 시작하는 위치 → 함수·반복문 안쪽 줄이 더 많은 화면에서 셀 전체가 한 단계 덜 들여써지던 문제, 09-29)
    OCR이 글자 상자를 왼쪽으로 늘려 잡은 줄 1~2개는 0칸 후보가 되지 못하게 무리 크기를 본다.
    화면에 들여쓴 줄만 보이면(def 줄이 화면 위로 잘림) 0칸을 알 수 없다 → 확실했던 화면의 위치(상자 왼쪽 기준)를 기억해 쓴다.
    texts: starts와 같은 순서의 줄 글자 (한 줄만 왼쪽에 있을 때 블록 머리 줄인지 보는 데 씀)"""
    global _base_memo
    if not starts:
        return 0
    near = lambda x: [y for y in starts if abs(y - x) <= char_w * 0.5]
    is_first = lambda i: bool(firsts and firsts[i])                # 셀 1번 줄 (firsts: 실행 괄호가 보이는 셀의 줄번호 1)
    is_head = lambda i: (texts is not None and bool(BLOCK_HEAD.search(texts[i].strip()))) or is_first(i)
    guess = box_left + _base_memo if box_left is not None and _base_memo is not None else None
    biggest = max(len(near(x)) for x in starts)

    def trusted(x):                                                # 0칸 무리로 믿을 만한지
        members = [i for i, y in enumerate(starts) if abs(y - x) <= char_w * 0.5]
        return (len(members) >= biggest * 0.3 or any(is_head(i) for i in members)
                or (guess is not None and abs(guess - x) <= char_w * 0.6))
    cands = [x for x in sorted(starts) if len(near(x)) >= 2 and trusted(x)]
    # 무리의 대표 위치: 테서랙트는 가장 왼쪽 (i·l 같은 좁은 글자는 잉크가 늦게 시작),
    # 패들은 가운데 값 (글자 위치를 조각 폭으로 나눠 추정해 좌우로 고르게 흔들림, 0칸 줄들이 약 0.6칸 폭에 퍼짐)
    # (패들도 잉크에 맞춘 뒤(paddle_ink_snap)는 테서랙트와 같은 잉크 상자라 가장 왼쪽)
    pick = statistics.median if config.load().get('ocr_engine') == 'paddle' and not _ink_snap() else min
    base = pick(near(cands[0])) if cands else min(starts)
    m = min(starts)
    even = lambda d: 1.5 <= d <= 16.5 and abs(d / 2 - round(d / 2)) * 2 <= 0.6   # 들여쓰기 단위(2칸)의 배수만큼 떨어짐
    four = lambda d: 3.5 <= d <= 16.5 and abs(d / 4 - round(d / 4)) * 4 <= 0.6   # 4칸의 배수만큼 떨어짐
    from_memo = False
    if m < base - char_w * 1.5:
        # 기준보다 왼쪽에 한두 줄만 있음 (0칸 줄이 한 줄만 보이는 화면) → 왼쪽 줄을 차례로 보고, 기억한 0칸과 같거나
        # 단위 배수만큼 떨어진 블록 머리 줄(def·for·if…, ':'로 끝남)이면 그 줄이 0칸 (가장 왼쪽 줄이 글자 상자가 늘어난 줄일 수 있음)
        for k in sorted((k for k, x in enumerate(starts) if x < base - char_w * 1.5), key=lambda k: starts[k]):
            x = starts[k]
            # 셀 1번 줄은 기억과 상관없이 0칸 (10-06: 'model.compile(' 한 줄만 0칸이고 ')' 줄을 못 읽은 화면에서 4칸 안쪽을 0칸으로
            # 잡아 'model.'이 실행 버튼으로 버려지고 들여쓰기가 모두 사라짐)
            # (4칸 단위로 떨어졌을 때만 — 2칸까지 믿으면 글자 상자가 왼쪽으로 늘어난 첫 줄 때문에 09-29 화면이 +2칸 됨)
            if (guess is not None and abs(guess - x) <= char_w * 0.6) or (is_first(k) and four((base - x) / char_w)) \
                    or (guess is None and is_head(k) and even((base - x) / char_w)):
                base = x
                break
    elif (guess is not None and _base_memo_age[0] <= 10 and 3.5 <= (m - guess) / char_w <= 12.5
          and even((m - guess) / char_w)
          # (10-07) 가장 왼쪽 무리에 셀 1번 줄이 있으면 그 줄이 0칸 — 기억이 어긋나 있어도 쓰지 않음
          # (10-07 수업: 기억이 4~6칸 어긋나 'import numpy as np'·'sgd = SGD(...)' 셀 전체가 4~6칸 밀림)
          and not any(is_first(k) for k, x in enumerate(starts) if abs(x - m) <= char_w * 0.5)):
        # 보이는 줄이 모두 기억한 0칸보다 한 단계(4칸) 이상 안쪽 = 들여쓴 줄만 보임 (def 줄이 화면 위로 잘림) → 기억한 0칸
        # 2칸 차이는 쓰지 않음: 실제 코랩 화면에서 기억이 2칸 어긋나 0칸 주석 줄이 +2칸 되던 문제 (09-29).
        # 최근 10화면 안에 확인된 기억만 씀
        base, from_memo = guess, True
    members = [i for i, y in enumerate(starts) if abs(y - base) <= char_w * 0.5]
    _base_memo_age[0] += 1
    if box_left is not None and not from_memo and (len(members) >= 3 or any(is_head(i) for i in members)):
        _base_memo = base - box_left                               # 확실한 0칸(3줄 이상 또는 블록 머리 줄)만 기억
        _base_memo_age[0] = 0
    return base


def _continued(wss):
    """줄마다 '앞 줄에서 연 괄호가 아직 안 닫혔는지'(괄호 안 줄바꿈) — 이런 줄은 들여쓰기가 자유라 단위에 맞추지 않는다"""
    depth, out = 0, []
    for ws in wss:
        out.append(depth > 0)
        t = re.sub(r'#.*', '', re.sub(r'(["\']).*?\1', '', ''.join(w['text'] for w in ws)))
        depth = max(0, depth + sum(t.count(ch) for ch in '([{') - sum(t.count(ch) for ch in ')]}'))
    return out


def _indent_grid(cells_wss, base_x, char_w):
    """화면의 들여쓰기 단위: 4칸(기본) 또는 2칸 (코랩 기본 설정 2칸) — 2·6·10칸 줄이 2개 이상이면 2칸"""
    raws = [(ws[0]['left'] - base_x) / char_w for wss in cells_wss
            for ws, cont in zip(wss, _continued(wss)) if ws and not cont]
    odd = sum(1 for r in raws if r > 1 and abs((r - 2) / 4 - round((r - 2) / 4)) * 4 <= 0.6)
    return 2 if odd >= 2 else 4


def _indents(wss, base_x, char_w, grid):
    """셀 줄마다 들여쓰기 칸 수. 좌표로 잰 칸 수(3.6·4.4 등)를 들여쓰기 단위의 배수로 맞춘다
    — 글자 폭 추정이 조금만 어긋나도 4칸이 5칸·3칸이 되던 문제 (09-29). 괄호 안 줄바꿈은 반올림만."""
    out = []
    for ws, cont in zip(wss, _continued(wss)):
        if not ws:
            out.append(0)
            continue
        r = (ws[0]['left'] - base_x) / char_w
        n = r / grid
        # 괄호 안 줄바꿈은 자유 들여쓰기(여는 괄호에 맞춤 등)라 단위 배수에 아주 가까울 때(0.6칸 이내)만 맞춤
        near_grid = abs(n - round(n)) * grid <= 0.6 if cont else abs(n - round(n)) <= 0.3
        out.append(max(0, grid * round(n)) if near_grid else max(0, round(r)))
    return out


def _renderer(base_x, char_w):
    # 패들(잉크 보정)은 단어 사이 공백을 패들이 읽은 글자에서 이미 나눴음 → 틈 크기로 공백 수를 다시 추측하지 않고 한 칸
    # (10-01: 잉크에 맞춘 상자는 틈이 좁아져 한글 단어끼리 붙던 문제)
    paddle = config.load().get('ocr_engine') == 'paddle' and _ink_snap()
    # 설정 grid_spaces (10-09): 패들 판독의 줄 안 공백을 고정폭 격자로 복원 — 영문·기호 단어 사이 틈을 글자 폭으로 나눠 칸 수를 셈.
    # 잉크에 맞춘 상자 사이라 공백 n칸이 약 n+0.4칸 폭으로 재짐(0904 4차시 영상 저장 화면 60장 실측: 1칸 1.1~1.5, 2칸 2.4, 3칸 3.4~3.6)
    # → round(틈/폭 − 0.4), 최소 1·최대 12. 한글이 낀 틈은 한글 폭이 일정하지 않아 한 칸 그대로. 이 경우 연속 공백을 하나로 줄이지 않음
    grid = paddle and config.load().get('grid_spaces', False)

    def render(ws, indent=None):
        if not ws:
            return ''
        s = ' ' * (max(0, round((ws[0]['left'] - base_x) / char_w)) if indent is None else indent)
        for i, w in enumerate(ws):
            if i:
                gap = w['left'] - (ws[i - 1]['left'] + ws[i - 1]['width'])
                # 테서랙트는 한글을 글자마다 끊어 읽음 → 한글끼리는 간격이 좁으면 붙인다
                both_ko = HANGUL.search(ws[i - 1]['text'][-1]) and HANGUL.search(w['text'][0])
                if grid and ASCII_GLYPH.match(ws[i - 1]['text'][-1]) and ASCII_GLYPH.match(w['text'][0]):
                    s += ' ' * max(1, min(12, round(gap / char_w - 0.4)))
                else:
                    s += ' ' if paddle else ' ' * max(0 if both_ko else 1, min(8, round(gap / char_w - (0.3 if both_ko else 0))))
            s += w['text']
        s = s.translate(SPACE_GLYPHS).rstrip()
        if grid:
            return s
        indent = len(s) - len(s.lstrip(' '))
        return s[:indent] + re.sub(' {2,}', ' ', s[indent:])      # 들여쓰기만 살리고 줄 안 공백은 하나로
    return render


ASCII_GLYPH = re.compile(r'[\x21-\x7e]')


def _near_only(ws, unit):
    """코드 옆에 겹친 다른 창(메신저 등)·셀 도구 아이콘 글자를 떼어낸다: 멀리 떨어진 첫 틈부터 뒤는 버림
    줄 맨 앞 줄번호와 코드 사이 틈은 빼고 본다 — 깊게 들여쓴 줄(8칸 이상)의 코드가 통째로 버려지던 문제 (09-29)"""
    out = ws
    for i in range(1, len(ws)):
        if i == 1 and re.fullmatch(r'\d{1,3}', ws[0]['text']):
            continue
        if ws[i]['left'] - (ws[i - 1]['left'] + ws[i - 1]['width']) > unit * FAR_GAP:
            out = ws[:i]
            break
    if len(out) == 2 and re.fullmatch(r'\d{1,3}', out[0]['text']) and out[1]['text'] in ('I', '|', 'l', '!'):
        return out[:1]                                             # 줄번호 뒤 한 글자 I·| = 마우스 커서 (빈 줄)
    return out


def _exec_number(gray, b):
    """실행된 괄호 [7] 안의 숫자 (못 읽으면 '?')"""
    if 'num' in b:                                                 # 주피터: 표시를 읽을 때 이미 숫자를 읽음 ([*]: 실행 중 = '?')
        return b['num'] or '?'
    crop = gray[max(0, b['y0'] - 3):b['y1'] + 3, max(0, b['x0'] - 3):b['x1'] + 3]
    im = Image.fromarray(crop).resize((crop.shape[1] * 3, crop.shape[0] * 3), Image.LANCZOS)
    t = pytesseract.image_to_string(im, config='--psm 7 -c tessedit_char_whitelist=0123456789[]')
    m = re.search(r'\d+', t)
    return m.group(0) if m else '?'


_ln_memo = None                      # 최근 화면에서 확실히 찾은 줄번호 열 위치 (셀 상자 왼쪽에서 글자 높이 몇 배)


def _number_ink(gray, ln_left, y, unit):
    """줄번호 칸(ln_left 근처)의 이 줄 높이에 글자 잉크가 있는지 — OCR이 줄번호를 못 읽었어도 숫자는 화면에 있음"""
    H, W = gray.shape
    x0, x1 = max(0, int(ln_left - unit * 0.8)), min(W, int(ln_left + unit * 1.3))
    y0, y1 = max(0, int(y - unit * 0.4)), min(H, int(y + unit * 0.4))
    if x1 <= x0 or y1 <= y0:
        return False
    return int((gray[y0:y1, x0:x1] < INK).sum()) >= max(6, int(unit * 0.3))


CLOSER = {'(': ')', '[': ']', '{': '}'}


def _close_brackets(code):
    """실행된 셀의 닫히지 않은 괄호를 닫는다 (10-02).
    여러 줄 호출의 마지막 줄 ')' 한 글자를 OCR이 빠뜨리거나 '2'·'그'·'(cid:)'로 읽는 일이 잦음(완성 코드 셀 96개 중 19개).
    실행됐다 = 실행할 때 문법이 맞았다 → 끝에 열린 괄호가 남았으면 OCR이 놓친 것:
    마지막 줄이 1~3글자짜리 엉뚱한 글자면 그 줄을 닫는 괄호로, 아니면 여는 줄 들여쓰기에 닫는 괄호 줄을 더한다"""
    lines = code.split('\n')
    stack = []                                                     # (괄호, 여는 줄 번호)
    for i, l in enumerate(lines):
        s = re.sub(r'(["\']).*?\1', '', l).split('#', 1)[0]       # 문자열·주석 밖만
        for ch in s:
            if ch in CLOSER:
                stack.append((ch, i))
            elif ch in ')]}':
                if not stack or CLOSER[stack[-1][0]] != ch:
                    return code                                    # 짝이 엇갈림 — 손대지 않음
                stack.pop()
    if not stack or len(stack) > 2 or stack[0][1] == len(lines) - 1:
        return code                                                # 여는 괄호가 마지막 줄 = 가로로 잘린 긴 줄일 수 있음 — 손대지 않음
    opener_line = lines[stack[0][1]]
    indent = opener_line[:len(opener_line) - len(opener_line.lstrip())]
    closing = indent + ''.join(CLOSER[ch] for ch, _ in reversed(stack))
    last = lines[-1].strip()
    if len(lines) - 1 > stack[-1][1] and 0 < len(last) <= 3 and not re.search(r'[A-Za-z_]', last) \
            and len(lines[-1]) - len(lines[-1].lstrip()) <= len(indent) + 1:
        lines[-1] = closing                                        # '2'·'그'·'-' 등 = 닫는 괄호를 잘못 읽음
    elif last.endswith('(cid:)'):
        lines[-1] = closing
    else:
        lines.append(closing)                                      # 닫는 괄호 줄을 아예 못 읽음
    return '\n'.join(lines)


def _bottom_open(gray, g, unit):
    """셀이 화면 아래 끝에 걸려 아래가 잘렸는지: 화면 끝에 닿았거나, 상자 아래에 테두리선이 없음
    (닫힌 상자는 아래 테두리 근처 가로줄이 거의 다 회색, 잘린 상자는 흰색 — 10-01 화면에서 1.0 대 0.08)"""
    H = gray.shape[0]
    if g['bottom'] >= H - unit:
        return True
    if not g['box']:
        return False
    l, r, b = g['box']['left'] + 20, g['box']['right'] - 20, g['box']['bottom']
    if r - l < 50:
        return False
    return not any((gray[y, l:r] < layout.LINE).mean() > 0.6 for y in range(max(0, b - 3), min(H, b + 5)))


TEXT_CLOSE = ('닫기', 'Close')         # 코랩 텍스트 셀 편집기 도구 막대의 닫기 버튼 글자


def _text_editor(gray, g, rows, unit):
    """편집 중인 코랩 텍스트 셀(10-01): 실행 괄호가 없는 테두리 상자 + 상자 위쪽 도구 막대에 '닫기'.
    도구 막대 아래 ~ 첫 가로선(그 아래는 미리보기) 사이의 글자 = 마크다운 원문 (편집기는 코드와 같은 고정폭 글꼴).
    아니면 None. (미리 써 둔 텍스트 셀은 편집 상태가 아니라 큰 제목 글씨로만 보여 수집하지 않음)"""
    if g['br'] is not None or not g['box'] or g['box'].get('jupyter'):
        return None
    close = [w for ws in rows for w in ws if w['text'].strip() in TEXT_CLOSE and w['top'] < g['top'] + unit * 3]
    if not close:
        return _text_editor_cut(gray, g, rows, unit)
    tb = max(w['top'] + w['height'] for w in close) + int(unit * 0.5)        # 도구 막대 아래
    box = dict(g['box'], top=tb)
    div = layout.divider(gray, box) if box['bottom'] - tb > 16 else None
    end = div if div is not None else g['bottom']
    text_rows = [(statistics.median(w['top'] + w['height'] / 2 for w in ws), ws) for ws in rows]
    text_rows = [(y, ws) for y, ws in text_rows if tb < y < end and not any(w in close for w in ws)]
    return dict(g=g, code_rows=[], out_rows=[], text_rows=text_rows)


def _exec_rule():
    """설정 complete_rule (10-07): 'exec' = 실행번호가 붙어야 완성 — ① 실행됨 그리고 (② 출력 또는 ③ 아래에 셀·선택 풀림).
    기본(any) = ①·②·③ 중 하나. 실행 안 된 채 다음 셀로 넘어간 치던 중 조각(`x.ilo[이]`, `??`)이 공개되던 문제를 막으려는 시험"""
    return config.load().get('complete_rule', 'any') == 'exec'


def _real_restart(info, idx, d, code_rows, ln_left, unit):
    """줄번호가 1·2로 되돌아간 것이 진짜 '출력 속 표 행 번호'인지 (10-07): 줄 위치로 짐작한 번호와 3 이상 차이 나고,
    다음 번호 줄이 d+1로 이어질 때만. 아니면 줄번호 하나를 잘못 읽은 것('21'을 '2'로) — 이걸 표로 보면 그 아래 코드 줄이
    통째로 출력으로 버려져 긴 셀의 아래 7줄이 사라졌음 (09-29 '#1.뼈대생성' 셀)"""
    n0, y0, _ = code_rows[-1]
    pitch = statistics.median([(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(code_rows, code_rows[1:]) if b[0] > a[0]] or [unit * 1.6])
    expected = n0 + max(1, round((info[idx][0] - y0) / pitch))
    if expected - d < 3:
        return False
    for y, ws in info[idx + 1:]:
        k = next((w for w in ws[:3] if abs(w['left'] - ln_left) <= unit and re.fullmatch(r'\d+', w['text'])), None)
        if k is not None:
            return int(k['text']) == d + 1
    return True                                                    # 다음 번호 줄이 없음 = 판단 근거 부족 → 예전처럼 표로 봄


def _text_editor_cut(gray, g, rows, unit):
    """위가 화면 밖으로 잘려 '닫기' 막대가 안 보이는 편집 중 텍스트 셀 (10-06: 다 친 '### 실습 데이터 불러오기 / - Keras…'가
    이 상태로만 보여 '###실습뎅'으로 공개됨). 조건: 실행 괄호 없음 + 상자가 화면 위 끝에 닿음 + 선택된(파란) 테두리 +
    상자 안 가로선(편집기/미리보기 경계) + 그 위 첫 줄이 상자 왼쪽 끝 바로 옆에서 '#'으로 시작 (코드 셀은 실행 버튼·줄번호 때문에
    코드가 상자 왼쪽에서 멀리 시작함). 첫 줄이 '#' 제목이 아니면 앞부분이 잘렸을 수 있어 쓰지 않음"""
    box = g['box']
    if g['top'] > unit or not box.get('selected'):
        return None
    div = layout.divider(gray, box)
    if div is None:
        return None
    text_rows = [(statistics.median(w['top'] + w['height'] / 2 for w in ws), ws) for ws in rows]
    text_rows = [(y, ws) for y, ws in text_rows if y < div]
    near = lambda ws: ws[0]['left'] < box['left'] + unit * 2
    start = next((i for i, (y, ws) in enumerate(text_rows) if near(ws) and ws[0]['text'].startswith('#')), None)
    if start is None or any(near(ws) for _, ws in text_rows[:start]):   # '#' 줄 위에 다른 원문 줄 = 앞부분이 잘림
        return None
    return dict(g=g, code_rows=[], out_rows=[], text_rows=text_rows[start:])


def _parse_layout(gray, lines, lay):
    H, W = gray.shape
    unit = statistics.median(w['height'] for ws in lines for w in ws)
    brs, bxs = lay['brackets'], lay['boxes']
    # ── 셀 영역: 괄호마다 그 괄호가 붙은 상자(없으면 다음 괄호까지).
    #    괄호 없는 상자 = 스크롤로 위가 잘린 셀 또는 실행 중(괄호 대신 회전 아이콘)인 셀
    geo, used = [], set()
    for b in brs:
        k = next((i for i, x in enumerate(bxs) if i not in used and x['top'] - unit <= b['y0'] <= x['bottom']), None)
        if k is not None:
            used.add(k)
            x = bxs[k]
            geo.append(dict(top=x['top'], bottom=x['bottom'], left=x['left'], right=x['right'], box=x, br=b))
        else:
            geo.append(dict(top=int(b['y0'] - unit), bottom=None, left=int(b['x1'] + unit), right=W, box=None, br=b))
    for i, x in enumerate(bxs):
        if i not in used:
            geo.append(dict(top=x['top'], bottom=x['bottom'], left=x['left'], right=x['right'], box=x, br=None))
    geo.sort(key=lambda g: g['top'])
    for i, g in enumerate(geo):
        if g['bottom'] is None:
            g['bottom'] = geo[i + 1]['top'] if i + 1 < len(geo) else H

    # ── 글자를 셀에 나눠 담기. 셀 밖(텍스트 셀·버튼·메뉴)은 버린다. 테두리에 걸친 도구 막대 아이콘도 여기서 빠진다
    per = [[] for _ in geo]
    # 화면 위·아래 끝에 걸린 줄은 반쯤 잘려 엉터리로 읽힌다 → 버림 (그 줄은 스크롤된 다른 화면에서 온전히 읽힌 것을 씀)
    edge = max(3, unit * 0.35)

    def clipped(ws):                                               # 끝에 닿았거나, 끝 근처인데 글자 키가 작음(윗부분·아랫부분이 잘림)
        top, bot = min(w['top'] for w in ws), max(w['top'] + w['height'] for w in ws)
        short = statistics.median(w['height'] for w in ws) < unit * 0.75
        return top <= edge or bot >= H - edge or (short and (top < unit * 1.5 or bot > H - unit * 1.5))
    lines = [ws for ws in lines if not clipped(ws)]
    for ws in lines:
        by = {}
        for w in ws:
            cy = w['top'] + w['height'] / 2
            for i, g in enumerate(geo):
                if g['top'] + 2 < cy < g['bottom'] - 2 and g['left'] + 2 <= w['left'] and w['left'] + w['width'] <= g['right'] + 2:
                    by.setdefault(i, []).append(w)
                    break
        for i, t in by.items():
            per[i].append(_near_only(sorted(t, key=lambda w: w['left']), unit))

    # ── 줄번호 열 (켜져 있으면 셀 안에서 코드 줄과 출력을 가르는 데 쓴다)
    # 상자 안 첫 가로선 = 코드와 출력의 경계. 줄번호 열은 경계선 위(코드 부분)에서만 찾는다 — 출력 속 표 행 번호 제외
    splits = [layout.divider(gray, g['box']) if g['box'] and not g['box'].get('jupyter') else None for g in geo]
    # 주피터 입력 칸의 줄번호는 칸 왼쪽 끝 여백에만 있다 (코드 속 '2B' 같은 한글 오인식 조각을 줄번호로 보지 않게)
    digit = [w for g, rows, sy in zip(geo, per, splits) for ws in rows for w in ws[:3]
             if is_line_no(w['text']) and (sy is None or w['top'] + w['height'] / 2 < sy)
             and not (g['box'] and g['box'].get('jupyter') and w['left'] > g['left'] + unit * 2.5)]
    col = _line_no_column(digit, unit)
    ln_left = col[0] if col and col[1] >= 2 else None             # 줄번호 2개 이상이 이어져야 줄번호 열 (그래프 눈금 1 하나 등 제외)
    global _ln_memo
    box_left = statistics.median(g['left'] for g in geo)
    if ln_left is not None and col[1] >= 3:                        # 확실히 찾은 줄번호 열 위치를 기억 (셀 상자 왼쪽 기준, 글자 높이 단위)
        _ln_memo = (ln_left - box_left) / unit
    elif ln_left is None and _ln_memo is not None:
        # 이번 화면엔 줄번호가 1개뿐이거나 잘못 읽힘 → 기억해 둔 위치에 숫자 같은 토큰이 있으면 그 위치를 줄번호 열로 씀
        guess = box_left + _ln_memo * unit
        if any(abs(w['left'] - guess) <= unit and re.match(r'[(|lI]?\d', w['text'])
               for rows in per for ws in rows for w in ws[:3]):
            ln_left = guess

    cells = []
    for g, rows, split_y in zip(geo, per, splits):
        rows = sorted(rows, key=lambda ws: min(w['top'] for w in ws))
        tc = _text_editor(gray, g, rows, unit)                     # 편집 중인 텍스트 셀 (10-01)
        if tc is not None:
            cells.append(tc)
            continue
        code_rows, out_rows = [], []                               # code_rows: (줄번호|None, y, 토큰들)
        info = [(statistics.median(w['top'] + w['height'] / 2 for w in ws), ws) for ws in rows]
        if ln_left is None:                                        # 줄번호가 없는 화면: 경계선 위 = 코드, 아래 = 출력
            for y, ws in info:
                (out_rows if split_y is not None and y > split_y else code_rows).append(ws if split_y is not None and y > split_y else (None, y, ws))
        else:
            # 1차: 줄번호가 붙은 줄 = 코드 줄 (경계선 아래·번호가 1부터 다시 시작한 뒤는 출력 속 표 행 번호)
            numbered, stop = {}, False
            for idx, (y, ws) in enumerate(info):
                if stop or (split_y is not None and y > split_y):
                    continue
                # 셀 상자 안 줄번호 열 위치의 짧은 토큰 = 줄번호 ('1'이 '(1'·'l'로 읽혀도 인정, 숫자를 못 읽으면 앞 줄 + 1)
                k = next((i for i, w in enumerate(ws[:3]) if abs(w['left'] - ln_left) <= unit and
                          (is_line_no(w['text']) or (len(w['text']) <= 3 and re.search(r'[1-9]|^[lI|i!]$', w['text'])))), None)
                if k is None:
                    continue
                if any(re.search(r'[A-Za-z가-힣]{2}', w['text']) for w in ws[:k]):
                    continue                                       # 숫자 왼쪽에 단어 = 출력 글자 ('Epoch 7/20'의 7, 10-06 학습 로그가 셀로 저장)
                d = re.search(r'\d+', ws[k]['text'])
                prev = code_rows[-1][0] if code_rows else 0
                # 번호가 1·2로 되돌아가면 출력 속 표 행 번호 (14를 4로 잘못 읽은 정도로는 끊지 않음 — 뒤에서 위치로 바로잡음)
                if split_y is None and d and code_rows and int(d.group(0)) <= min(prev, 2) \
                        and _real_restart(info, idx, int(d.group(0)), code_rows, ln_left, unit):
                    stop = True                                    # 번호가 다시 1부터 = 출력 속 표 행 번호
                    continue
                w = ws[k]
                rest = ws[k + 1:]
                m = LINE_NO.match(w['text'])
                if m and m.group(2):                               # "1#" 처럼 붙은 경우
                    w0 = dict(w)
                    w0['text'] = m.group(2)
                    w0['left'] += int(w['width'] * len(m.group(1)) / len(w['text']))
                    rest = [w0] + rest
                code_rows.append((int(d.group(0)) if d else prev + 1, y, rest))
                numbered[idx] = len(code_rows) - 1
            y_last = code_rows[-1][1] if code_rows else None
            # 2차: 번호 없는 줄 — 마지막 코드 줄보다 아래면 출력, 코드 줄 사이면 같은 줄 조각(합침)·줄바꿈된 긴 줄·아이콘 부스러기
            unread = []
            for idx, (y, ws) in enumerate(info):
                if idx in numbered:
                    continue
                # 코드 줄 사이인데 줄번호 칸에 글자 잉크가 있음 = OCR이 줄번호만 못 읽은 새 줄 (10-02: 패들이 한 자리 번호 5~8을
                # 못 읽어 4~8번 줄이 '자동 줄바꿈된 긴 줄'로 보고 한 줄로 합쳐지던 문제 — 진짜 줄바꿈 줄은 줄번호 칸이 비어 있음)
                if y_last is not None and y < y_last - unit * 0.6 and (split_y is None or y < split_y) \
                        and _number_ink(gray, ln_left, y, unit):
                    unread.append((y, [w for w in ws if w['left'] > ln_left + unit * 1.3]))   # 줄번호 칸의 잘못 읽힌 글자('S' 등)는 뺌
                    continue
                if y_last is None or y > y_last + unit * 0.6:
                    out_rows.append(ws)
                    continue
                if not re.search(r'[0-9A-Za-z가-힣]', ''.join(w['text'] for w in ws)):
                    continue                                       # 부스러기(_ | 등)
                j = min(range(len(code_rows)), key=lambda j: abs(code_rows[j][1] - y))
                n0, y0, ws0 = code_rows[j]
                if abs(y0 - y) < unit * 0.6:                       # OCR이 같은 줄을 둘로 나눔 → 합치고 멀리 떨어진 아이콘 글자는 잘라냄
                    code_rows[j] = (n0, y0, _near_only(sorted(ws0 + ws, key=lambda w: w['left']), unit))
                elif split_y is not None:                          # 경계선 위 번호 없는 줄 = 자동 줄바꿈된 긴 코드 줄 → 바로 위 줄에 붙임
                    j = max((j for j in range(len(code_rows)) if code_rows[j][1] < y), default=None)
                    if j is not None:
                        n0, y0, ws0 = code_rows[j]
                        code_rows[j] = (n0, y0, ws0 + ws)
                # 그 밖(경계선 없는 셀의 코드 줄 사이 번호 없는 글자 = 도구 막대 아이콘 등)은 버림
            if unread:                                             # 번호를 못 읽은 줄: 위 줄 번호 + 줄 간격으로 번호를 매기고 위치 순으로 (뒤에서 위치 다수결로 다시 맞춤)
                pitch = statistics.median([(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(code_rows, code_rows[1:])
                                           if b[0] > a[0]] or [unit * 1.6])
                for y, ws in unread:
                    above = max((r for r in code_rows if r[1] < y), key=lambda r: r[1], default=None)
                    n = above[0] + max(1, round((y - above[1]) / pitch)) if above else 1
                    code_rows.append((n, y, ws))
                code_rows.sort(key=lambda r: r[1])
        code_rows = [(n, y, [] if is_noise(''.join(w['text'] for w in ws)) else ws) for n, y, ws in code_rows]
        # 빈 셀 안내 문구는 연한 회색 글자 → OCR이 글자를 깨뜨려도(BSS ASSL 시로 … 샘성하세요) 색으로 걸러냄
        # (한 줄짜리 셀에만 적용 — 안내 문구는 빈 셀의 1번 줄에만 나옴)
        if len(code_rows) == 1 and code_rows[0][2] and _ink(gray, code_rows[0][2]) > FAINT:
            code_rows = [(code_rows[0][0], code_rows[0][1], [])]
        out_rows = [ws for ws in out_rows if not is_noise(''.join(w['text'] for w in ws))]
        # 괄호 없는 상자(위가 잘린 셀·실행 중인 셀)는 줄번호 붙은 코드 줄이 보일 때만 셀로 인정
        # — 출력만 보이는 상자(그래프·df.info() 결과), 텍스트 셀 편집 상자, 알림창은 여기서 빠진다
        if g['br'] is None and not any(n is not None for n, _, _ in code_rows if ln_left is not None):
            continue
        # 괄호 없는 상자는 화면 위에 걸려 윗부분이 잘린 셀일 때만 — 화면 중간의 괄호 없는 상자는 텍스트 셀 편집기 등
        if g['br'] is None and g['top'] > unit * 0.5:
            continue
        # 괄호 없는 상자의 맨 위 줄이 줄번호 코드 줄이 아니면 출력 부분이 보이는 것 (표 머리·행 번호 등) → 셀 아님
        if g['br'] is None and rows and not (code_rows and code_rows[0][1] <= min(
                statistics.median(w['top'] + w['height'] / 2 for w in ws) for ws in rows) + 1):
            continue
        cells.append(dict(g=g, code_rows=code_rows, out_rows=out_rows))

    if not cells:
        return {'kind': 'other', 'cells': []}

    # ── 코드 기준선·글자 폭 (화면 전체 공통)
    toks = [w for c in cells for _, _, ws in c['code_rows'] for w in ws]
    char_w = _char_width([w for w in toks if w['text'].isascii() and len(w['text']) >= 2], unit)
    starts, texts, firsts = [], [], []
    for c in cells:
        for n, _, ws in c['code_rows']:
            t = [w for w in ws if not (len(w['text']) == 1 and not w['text'].isalnum() and w['text'] != '#')]
            if t:
                starts.append(t[0]['left'])
                texts.append(' '.join(w['text'] for w in t))
                # 실행 괄호가 보이는(위가 안 잘린) 셀의 1번 줄 = 파이썬에서 반드시 0칸 (10-06)
                firsts.append(ln_left is not None and n == 1 and c['g']['br'] is not None)
    # 기억한 0칸의 기준점 = 테두리를 실제로 찾은 셀 상자의 왼쪽 (괄호만 찾은 셀은 상자 위치를 대충 잡아 화면마다 흔들림 → 0칸이 2칸 밀리던 문제)
    real_boxes = [c['g']['box']['left'] for c in cells if c['g']['box'] and 'text_rows' not in c]
    base_x = _base_x(starts, char_w, statistics.median(real_boxes) if real_boxes else None, texts, firsts)
    render = _renderer(base_x, char_w)
    grid = _indent_grid([[ws for _, _, ws in c['code_rows']] for c in cells], base_x, char_w)

    # 아래 셀에 '실제 코드'가 있는지 — 주석(#)만 있는 셀은 치지 않음 (강사가 제목 주석을 먼저 적어 두고 나중에 코드를 채우는 경우)
    has_code = [any(ws and not ws[0]['text'].startswith('#') for _, _, ws in c['code_rows']) for c in cells]
    result = []
    for i, c in enumerate(cells):
        g = c['g']
        if 'text_rows' in c:                                       # 텍스트 셀: 마크다운 원문 그대로 (들여쓰기 계산 없음)
            tr = c['text_rows']
            ys = [y for y, _ in tr]
            pitch = max(unit, statistics.median([b - a for a, b in zip(ys, ys[1:])])) if len(ys) > 1 else unit * 1.5
            out = []
            for j, (y, ws) in enumerate(tr):
                if j:                                              # 줄 간격이 벌어진 만큼 빈 줄 (최대 2줄)
                    out += [''] * min(2, max(0, round((y - tr[j - 1][0]) / pitch) - 1))
                line = render(ws, 0).translate(QUOTES).strip()
                out.append('' if line in ('I', '|', 'l', '!') else line)   # 빈 편집기의 커서만 읽힌 줄
            # 편집 중에는 늘 '작업 중' → 완성은 저장 과정에서 (뒤 셀이 저장되면, pipeline.ingest)
            result.append({'code': '\n'.join(out).strip('\n'), 'first_line': 1, 'headless': False, 'top_cut': False,
                           'wide_cut': False, 'exec_count': None, 'output': '', 'complete': False, 'text': True})
            continue
        rows = [(n, y, [w for w in ws if w['left'] >= base_x - char_w * 1.5])   # 기준선보다 왼쪽 = 실행 버튼·… 표시
                for n, y, ws in c['code_rows']]
        if ln_left is not None:
            rows = _fix_line_numbers(rows, unit)                   # 잘못 읽힌 줄번호(13→193 등)를 화면 위치로 바로잡음
            nums = [n for n, _, _ in rows]
            first = min(nums) if nums else 1
            ind = _indents([ws for _, _, ws in rows], base_x, char_w, grid)
            by_n = {n: clean_code(render(ws, k)) for (n, _, ws), k in zip(rows, ind)}
            code = '\n'.join(by_n.get(n, '') for n in range(first, max(nums) + 1)).strip('\n') if nums else ''
        else:
            first = None                                           # 줄번호가 없으면 위가 잘린 셀의 시작 줄을 모름
            ys = [y for _, y, _ in rows]
            pitch = max(unit, statistics.median([b - a for a, b in zip(ys, ys[1:])])) if len(ys) > 1 else unit * 1.5
            out = []
            ind = _indents([ws for _, _, ws in rows], base_x, char_w, grid)
            for j, (_, y, ws) in enumerate(rows):
                if j:                                              # 줄 간격이 벌어진 만큼 빈 줄 (한 번에 최대 3줄)
                    out += [''] * min(3, max(0, round((y - rows[j - 1][1]) / pitch) - 1))
                out.append(clean_code(render(ws, ind[j])))
            code = '\n'.join(out).strip('\n')
        top_cut = (g['br'] is None and g['top'] <= 3) or bool(first and first > 1)
        wide = any(ws and ws[-1]['left'] + ws[-1]['width'] > g['right'] - char_w * 1.5 for _, _, ws in rows)
        executed = bool(g['br'] and g['br']['executed'])
        bottom_cut = _bottom_open(gray, g, unit)
        output = [render(ws).strip() for ws in c['out_rows']]
        output = [t for t in output if re.search(r'[0-9A-Za-z가-힣]', t) and not any(p in t for p in PLACEHOLDER)]
        result.append({
            'code': code,
            'first_line': (first if top_cut else 1),               # None = 위가 잘렸고 시작 줄 모름
            'headless': g['br'] is None,                           # 괄호가 안 보임 (새 셀로 저장하지 않고 기존 셀 갱신만)
            'top_cut': top_cut,
            # 셀이 화면 아래 끝에 걸려 아래가 잘림 (첫 몇 줄만 보임) — 저장 셀과 비교할 때 앞부분끼리 (10-01)
            'bottom_cut': bottom_cut,
            'wide_cut': wide,
            'exec_count': _exec_number(gray, g['br']) if executed else None,
            'output': '\n'.join(output[:10]),
            # 완성 판정: 실행됨(괄호 안 숫자) / 출력이 생김 / 아래에 코드가 든 셀이 있음(강사가 넘어감)
            # / 아래에 빈 새 셀만 있으면 이 셀이 선택(파란 테두리, 작업 중)이 아닐 때만 — 빈 셀을 미리 만들어 두고 위 셀을 치는 경우
            # / 선택된 셀(파란 테두리 = 강사가 지금 치는 중)은 실행하거나 출력이 생기기 전까지 완성 아님 (09-29)
            # / 이 셀 자체가 주석만 있으면(제목만 적어 둔 틀) 실행 전까지 완성 아님
            'complete': (executed if _exec_rule() else True) and
                        ((False if _exec_rule() else executed) or bool(output) or
                         (has_code[i] and not (g['box'] and g['box'].get('selected')) and
                          (any(has_code[i + 1:]) or i < len(cells) - 1))),
            # 선택된 셀이 실행번호·출력 '때문에만' 완성인지 — 코랩은 실행했던 셀을 고쳐도 예전 [19]·출력을 그대로 남김
            # → 저장 과정에서 그 번호가 최근 실행번호보다 오래됐으면 완성 아님 (pipeline._stale_run, 10-01)
            'selected': bool(g['box'] and g['box'].get('selected')),
        })
    return {'kind': 'code', 'cells': result}


def _parse_line_numbers(img, lines):
    """(예비) 괄호가 안 보이는 화면: 줄번호로 셀을 나눈다"""

    # 1) 줄번호 열 찾기: 숫자로 시작하는 토큰이 세로로 모인 x 위치 중 '코랩 줄번호답게' 이어지는 열
    #    (줄번호 앞에 실행 버튼·아이콘이 같이 읽혀도 열 위치로 가려낸다)
    # 줄번호는 줄 맨 앞 (앞에 실행 버튼·[7] 정도만 올 수 있음) → 표 안의 숫자 값(4, 1, 1 …)은 후보에서 뺀다
    digit = [w for ws in lines for i, w in enumerate(ws[:3]) if is_line_no(w['text'])
             and not any(re.search(r'[A-Za-z가-힣]{2}', x['text']) for x in ws[:i])]   # 'Epoch 3/50'의 3 제외 (10-06)
    if len(digit) < 2:
        return {'kind': 'other', 'cells': []}
    unit = statistics.median(w['height'] for w in digit)          # 글자 높이 ≈ 줄번호 열 허용 폭

    def col_score(x):
        """코랩 줄번호는 셀마다 1부터 다시 시작하고 0이 없다 → 위에서부터 이어지는 번호 묶음 중
        1로 시작하는 묶음(맨 위 묶음은 스크롤로 잘렸을 수 있어 2~30 시작도 인정)의 개수만 센다.
        표 행 번호(0, 1, 2 …)·df.tail()의 큰 번호는 점수 0."""
        col = sorted((d for d in digit if abs(d['left'] - x) <= unit), key=lambda d: d['top'])
        score, run, top = 0, [], True
        for n in [int(LINE_NO.match(d['text']).group(1)) for d in col] + [None]:
            if run and (n is None or n <= run[-1]):
                if run[0] == 1 or (top and 1 < run[0] <= 30):
                    score += len(run)
                run, top = [], False
            if n is not None:
                run.append(n)
        return score

    ln_left = max(sorted({w['left'] for w in digit}), key=col_score)
    col = [d for d in digit if abs(d['left'] - ln_left) <= unit]
    if col_score(ln_left) < 2 or sum(list_marker(d['text']) for d in col) * 2 > len(col):   # 번호 대부분이 '1.' 꼴 → PPT 목록
        return {'kind': 'other', 'cells': []}
    ln_w = unit * 0.6

    def near_only(ws):
        """코드 옆에 겹친 다른 창(메신저 등)·셀 도구 아이콘 글자를 떼어낸다: 멀리 떨어진 첫 틈부터 뒤는 버림"""
        for i in range(1, len(ws)):
            if ws[i]['left'] - (ws[i - 1]['left'] + ws[i - 1]['width']) > unit * FAR_GAP:
                return ws[:i]
        return ws

    parsed = []                                                    # (줄번호|None, 토큰들, 실행번호|None)
    for ws in lines:
        ws = list(ws)
        exec_no, lineno = None, None
        k = next((i for i, w in enumerate(ws) if abs(w['left'] - ln_left) <= unit and is_line_no(w['text'])), None)
        if k is not None and any(re.search(r'[A-Za-z가-힣]{2}', w['text']) for w in ws[:k]):
            k = None                                               # 숫자 왼쪽에 단어 = 출력 글자 ('Epoch 3/50'의 3, 10-06)
        if k is not None:
            gutter, w = ws[:k], ws[k]
            for g in gutter:                                       # 줄번호 왼쪽: 실행번호 [n] 또는 아이콘
                if EXEC.match(g['text']):
                    exec_no = EXEC.match(g['text']).group(1)
            m = LINE_NO.match(w['text'])
            lineno = int(m.group(1))
            rest = m.group(2)
            ws = ws[k + 1:]
            if rest:                                               # "1#" 처럼 붙은 경우
                w0 = dict(w); w0['text'] = rest
                w0['left'] += int(w['width'] * len(m.group(1)) / len(w['text']))
                ws = [w0] + ws
        else:
            ws = [w for w in ws if w['left'] > ln_left - unit * 2]  # 왼쪽 끝 아이콘은 버림
        ws = near_only(ws)
        if is_noise(''.join(w['text'] for w in ws)):          # 빈 셀 안내·알림창 → 내용 없는 줄 (셀 경계는 유지)
            ws = []
        parsed.append((lineno, ws, exec_no))

    code_tokens = [w for n, ws, _ in parsed if n is not None for w in ws]
    ascii_tokens = [w for w in code_tokens if w['text'].isascii() and len(w['text']) >= 2]
    char_w = statistics.median(w['width'] / len(w['text']) for w in ascii_tokens) if ascii_tokens else ln_w
    # 코드 기준선: 가장 많은 줄이 시작하는 x (줄 앞 부스러기 기호는 빼고 셈)
    starts = []
    for n, ws, _ in parsed:
        toks = [w for w in ws if not (len(w['text']) == 1 and not w['text'].isalnum() and w['text'] != '#')]
        if n is not None and toks:
            starts.append(toks[0]['left'])
    base_x = max(starts, key=lambda x: (sum(abs(y - x) <= char_w * 0.5 for y in starts), -x)) if starts else 0
    img_w = img.width
    paddle = config.load().get('ocr_engine') == 'paddle' and _ink_snap()   # _renderer와 같음 (10-06: 이 줄이 빠져 NameError)

    def render(ws):
        if not ws:
            return ''
        s = ' ' * max(0, round((ws[0]['left'] - base_x) / char_w))
        for i, w in enumerate(ws):
            if i:
                gap = w['left'] - (ws[i - 1]['left'] + ws[i - 1]['width'])
                # 테서랙트는 한글을 글자마다 끊어 읽음 → 한글끼리는 간격이 좁으면 붙인다
                both_ko = HANGUL.search(ws[i - 1]['text'][-1]) and HANGUL.search(w['text'][0])
                s += ' ' if paddle else ' ' * max(0 if both_ko else 1, min(8, round(gap / char_w - (0.3 if both_ko else 0))))
            s += w['text']
        s = s.translate(SPACE_GLYPHS).rstrip()
        indent = len(s) - len(s.lstrip(' '))
        return s[:indent] + re.sub(' {2,}', ' ', s[indent:])      # 들여쓰기만 살리고 줄 안 공백은 하나로

    # 2) 셀 나누기: 줄번호 1 또는 줄번호가 되돌아가면 새 셀
    cells, cur, pending_exec = [], None, None
    for lineno, ws, exec_no in parsed:
        if exec_no is not None:
            pending_exec = exec_no
        if lineno is not None:
            if cur is None or lineno == 1 or lineno <= max(cur['lines']):
                cur = {'first': lineno, 'lines': {}, 'exec': pending_exec, 'output': [], 'wide_cut': False}
                cells.append(cur)
                pending_exec = None
            cur['lines'][lineno] = clean_code(render(ws))
            if ws and ws[-1]['left'] + ws[-1]['width'] > img_w - char_w * 1.5:
                cur['wide_cut'] = True
        elif cur is not None and ws:
            text = render(ws).strip()
            if not any(p in text for p in PLACEHOLDER):
                cur['output'].append(text)

    def code_of(c):
        return '\n'.join(c['lines'].get(n, '') for n in range(c['first'], max(c['lines']) + 1)).strip('\n')

    def not_code(c):                                               # PPT 목록·표 등: 줄 절반 이상이 코드 같지 않음
        ls = [l for l in code_of(c).splitlines() if l.strip()]
        return bool(ls) and sum(map(code_like, ls)) * 2 < len(ls)

    cells = [c for c in cells if not not_code(c)]
    if not cells:
        return {'kind': 'other', 'cells': []}
    result = []
    for i, c in enumerate(cells):
        code = code_of(c)
        # 완성 판정: 아래에 다음 셀이 있음(강사가 넘어감) / 실행번호가 붙음 / 출력이 생김
        done = i < len(cells) - 1 or bool(c['exec']) or bool(c['output'])
        if _exec_rule():                                               # (10-07) 실행돼야 완성
            done = bool(c['exec']) and (i < len(cells) - 1 or bool(c['output']))
        result.append({
            'code': code,
            'first_line': c['first'],
            'top_cut': c['first'] > 1,
            'wide_cut': c['wide_cut'],
            'exec_count': c['exec'],
            'output': '\n'.join(c['output'][:10]),
            'complete': done,
        })
    return {'kind': 'code', 'cells': result}


if __name__ == '__main__':
    import sys
    for p in sys.argv[1:]:
        r = parse(Image.open(p))
        print('=====', p, r['kind'])
        for c in r['cells']:
            print(f"--- 셀 (줄 {c['first_line']}~, 실행번호 {c['exec_count']}, 완성 {c['complete']}, 위잘림 {c['top_cut']}, 가로잘림 {c['wide_cut']})")
            print(c['code'])
            if c['output']:
                print('  [출력]', c['output'][:80])
