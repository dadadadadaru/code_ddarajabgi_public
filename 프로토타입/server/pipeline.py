"""화면 이미지 → 셀 매칭·저장 → (완성 셀) LLM 교정·검사, 그리고 학생 요청(다음 코드 받기·코드 설명) 처리."""
import ast
import difflib
import json
import queue
import re
import threading
from datetime import datetime

import config
import db
import llm
import ocr
from config import FRAMES

INSPECT = {'info', 'head', 'tail', 'describe', 'shape', 'print', 'type', 'len', 'dtypes', 'value_counts',
           'columns', 'isnull', 'isna', 'nunique', 'unique', 'display', 'sample', 'size', 'index'}
_jobs = queue.Queue()
_queued = set()                      # 교정 대기열에 이미 있는 셀 (같은 셀을 여러 번 넣어 LLM 호출이 밀리지 않게)
_qlock = threading.Lock()


def _queue(cid):
    with _qlock:
        if cid in _queued:
            return
        _queued.add(cid)
    _jobs.put(cid)


# ── 코드 도구 ──────────────────────────────────────────────────────────────
def norm(code):
    return re.sub(r'\s+', '', code or '')


def ratio(a, b):
    a, b = norm(a), norm(b)
    return difflib.SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def _python_only(code):
    return '\n'.join('' if l.lstrip().startswith(('!', '%')) else l for l in code.splitlines())


def syntax_ok(code):
    try:
        ast.parse(_python_only(code))
        return True
    except SyntaxError:
        return False


def kind_of(code):
    """값 확인용 셀(df.info() 등)인지 — 변수 저장·import·정의가 있으면 일반"""
    try:
        tree = ast.parse(_python_only(code))
    except SyntaxError:
        return '일반'
    if not tree.body or not all(isinstance(s, ast.Expr) for s in tree.body):
        return '일반'
    for s in tree.body:
        v = s.value
        if isinstance(v, ast.Call):
            f = v.func
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ''
            if name not in INSPECT:
                return '일반'
        elif not isinstance(v, (ast.Name, ast.Attribute, ast.Subscript)):
            return '일반'
    return '확인용'


def default_title(code):
    for l in code.splitlines():
        t = l.strip()
        if t.startswith('#') and len(t) > 2:
            return t.lstrip('#').strip()[:40]
    for l in code.splitlines():
        if l.strip():
            return l.strip()[:40]
    return '(빈 셀)'


def default_keywords(code):
    words = re.findall(r'(?:import|from|def|class)\s+([\w.]+)|([A-Za-z_]\w{2,})\s*\(', code)
    out = []
    for a, b in words:
        w = a or b
        if w and w not in out:
            out.append(w)
    return out[:10]


# ── 수집: 이미지 → 셀 저장 ────────────────────────────────────────────────────
# ── 쓰레기 셀 거르기 (10-06, 설정 junk_filter — 기본 켬) ─────────────────────────────────────────
NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_]+')
LOG_LINE = re.compile(r'\d+\s*m?s/step|━|^\s*Epoch\s*\d+\s*/\s*\d+|(?<![\'"\w])(val_)?(loss|accuracy|acc)\s*:\s*\d')
BUTTON = re.compile(r'^[0oOA©⊙@]\s+(?=[A-Za-z_#(\[])')
# 설정 pipe_to_l (10-07): 영문 글자에 바로 붙은 '|'는 'l' — 코랩 글꼴(굴림체)에서 l·|·I가 거의 같아 'p|t', '|oss', 'labe|'로 읽힘.
# 이름 안에는 '|'가 올 수 없고, 비트 OR '|'는 보통 앞뒤를 띄어 씀
PIPE_IN_WORD = re.compile(r'(?<=[A-Za-z_])\|(?=[A-Za-z_(.=\[])|(?<=[A-Za-z_])\|(?=\s*[=,)\]])|(?<![A-Za-z_|])\|(?=[a-z]{2})')


JAMO = re.compile('[ㄱ-ㅣ]')                               # 한글 낱자모 (완성되지 않은 글자)
STR_LIT = re.compile(r'"[^"]*"|\'[^\']*\'')


def cfg_junk():
    return config.load().get('junk_filter', True)


def _junk(code):
    """셀로 저장하면 안 되는 판독: ① 기호뿐 — 주석을 뺀 부분에 영문 이름(2글자 이상)이 없고 문법도 안 맞음
    (`??`·`3?`·`33 —`·`<> - 9 == − € - :`, 강사가 쳐 둔 자리 표시·화면 부스러기. 문법이 맞는 `10 + 3`은 남김)
    ② 학습 로그 — `…ms/step`·`━`·`Epoch 3/20`·따옴표 없는 `loss: 0.2`가 있는 줄이 절반 이상"""
    lines = [l for l in code.splitlines() if l.strip()]
    if not lines:
        return False
    body = '\n'.join(l.split('#', 1)[0] for l in lines)
    if not NAME.search(body) and not syntax_ok(code) and body.strip():
        return True
    # ③ (10-10, 설정 junk_jamo) 주석·문자열 밖 코드 줄마다 낱자모(ㄷ·ㄹ…)가 있음 — 한글 입력 중 조합 부스러기
    # (`크ㄷ자기|a크ㄷㄹ시서`가 한글 이름이라 문법이 맞아 ①을 통과해 완성 셀로 공개됨, 신규가치분석 수업)
    if config.load().get('junk_jamo', True):
        code_lines = [STR_LIT.sub('', l.split('#', 1)[0]) for l in lines]
        code_lines = [l for l in code_lines if l.strip()]
        if code_lines and all(JAMO.search(l) for l in code_lines):
            return True
    return sum(bool(LOG_LINE.search(l)) for l in lines) * 2 >= len(lines)


def _strip_button(code):
    """첫 줄 앞에 실행 버튼(▶)이 '0'·'o'·'A'로 읽혀 붙은 판독 → 떼면 문법이 맞을 때만 뗌 (`0 img`, `0 y_train[7]`)"""
    first, _, rest = code.partition('\n')
    m = BUTTON.match(first)
    if not m or syntax_ok(code):
        return code
    fixed = first[m.end():] + ('\n' + rest if rest else '')
    return fixed if syntax_ok(fixed) else code


# ── 판독 정리 3종 (10-09, 설정 ocr_cleanup) — 셀 추적 실험(학습자료/측정도구/astra개선.md v7.0~v8)에서 찾은 판독 찌꺼기 ──────
BR_ONLY = re.compile(r'\s*\[\s*[\d*]*\s*\]\s*')                  # 실행 괄호만 있는 줄 '[]'·'[15]'
EXEC_TIME = re.compile(r'\s*[√✓vV]?\s*\d+\s*(초|분|ms|s)\s*')      # 괄호 아래 실행 시간 표시 '✓ 0초'
LN_PREFIX = re.compile(r'^\s*(?:[0oO]\s+)?(\d{1,3})\s{2,}(.*)$')  # 줄번호가 코드로 섞인 줄 '1   %pwd' (앞에 실행 버튼 '0'이 붙기도)


def _cleanup(code):
    """① 첫 줄이 괄호뿐이면 뗌 ② 실행 시간 표시 줄을 뺌 ③ 모든 (빈 줄 아닌) 줄이 1, 2, 3…으로 이어지는 번호 + 공백 두 칸 이상으로
    시작하면 줄번호가 코드로 섞인 것 → 번호를 뗌 (한 줄이라도 안 맞으면 손대지 않음 — 'a = 1   # x' 같은 코드 보호)"""
    lines = code.split('\n')
    if lines and BR_ONLY.fullmatch(lines[0]):
        lines = lines[1:]
    lines = [l for l in lines if not EXEC_TIME.fullmatch(l)]
    out, expect = [], 1
    for l in lines:
        if not l.strip():
            out.append('')
            continue
        m = LN_PREFIX.match(l)
        if not m or int(m.group(1)) != expect:
            out = None
            break
        out.append(m.group(2))
        expect += 1
    if out is not None and expect > 1:
        lines = out
    return '\n'.join(lines).strip('\n')


# ── 화면 이미지 저장 안 함 (10-12, 설정 keep_frames — 기획 발표 피드백 ① "굳이 저장하지 말고 삭제") ──────
# 끄면 화면을 디스크에 저장하지 않고 메모리에만 최근 MEM_FRAMES장 둔다 → Gemini 교정(분당 8회라 몇 분 늦을 수 있음)이 그 화면을 씀.
# 교정 뒤 '검수 필요' 셀의 화면만 파일로 남겨 운영 화면 '원본 화면'으로 확인 → 운영자가 고쳐 저장하거나 셀을 지우면 그 파일도 지움
MEM_FRAMES = 60
_mem_frames = {}                     # 화면 이름 → PIL 이미지 (넣은 순서 = 오래된 순서)
_mem_lock = threading.Lock()


def keep_frames():
    return config.load().get('keep_frames', True)


def frame_file(name):
    """교정에 쓸 화면 파일 경로 — 디스크에 있으면 그대로, 메모리에만 있으면 임시 파일로 써서 (없으면 None)"""
    if not name:
        return None
    path = FRAMES / name
    if path.exists():
        return path
    with _mem_lock:
        img = _mem_frames.get(name)
    if img is None:
        return None
    tmp = config.DATA / f'_tmp_{name}'
    img.save(tmp)
    return tmp


def keep_review_frame(name):
    """'검수 필요' 셀의 화면은 검수 끝날 때까지 파일로 남김 (메모리에 있을 때만)"""
    with _mem_lock:
        img = _mem_frames.get(name)
    if img is not None and not (FRAMES / name).exists():
        img.save(FRAMES / name)


def drop_review_frame(cid):
    """운영자가 고쳐 저장했거나 셀을 지움 → 그 셀만 쓰던 검수용 화면 파일 삭제 (화면 저장을 끈 경우만)"""
    if keep_frames():
        return
    row = db.get(cid)
    if not row or not row['frame']:
        return
    others = db.query('SELECT COUNT(*) AS n FROM cells WHERE frame = ? AND id != ? AND review IS NOT NULL', (row['frame'], cid))
    if not others[0]['n']:
        (FRAMES / row['frame']).unlink(missing_ok=True)


def ingest(image, source='auto'):
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    path = FRAMES / f'{stamp}.png'
    if keep_frames():
        image.save(path)
    else:
        with _mem_lock:
            _mem_frames[path.name] = image
            while len(_mem_frames) > MEM_FRAMES:
                del _mem_frames[next(iter(_mem_frames))]
    parsed = ocr.parse(image)
    db.add_frame(path.name, parsed['kind'], len(parsed['cells']))
    if parsed['kind'] != 'code':
        return {'kind': parsed['kind'], 'cells': []}
    cfg = config.load()
    if cfg_junk():
        for c in parsed['cells']:
            if not c.get('text'):
                c['code'] = _strip_button(c['code'])
    if config.load().get('pipe_to_l', True):
        for c in parsed['cells']:
            if not c.get('text'):
                c['code'] = PIPE_IN_WORD.sub('l', c['code'])
    if config.load().get('ocr_cleanup', False):
        for c in parsed['cells']:
            if not c.get('text'):
                c['code'] = _cleanup(c['code'])
    shown = [c for c in parsed['cells'] if c['code'].strip() and not (cfg_junk() and not c.get('text') and _junk(c['code']))]   # 화면 위→아래 순서
    for c in shown:
        if _stale_run(c, parsed['cells']):
            c['complete'] = False
    matches = _match(shown, cfg)
    # 위가 잘린 조각·괄호가 안 보이는 셀은 이미 저장된 셀을 갱신할 때만 쓴다 (처음 보는 조각은 시작을 몰라 저장하지 않음)
    saved = []
    for c, row in zip(shown, matches):
        if row:
            saved.append(_upsert(c, row, path.name))
        elif _new_ok(c):
            first = _confirmed(c)                                  # 새 셀: 확인된 경우만 저장 (없으면 None)
            if first is not None:
                r = _upsert(c, None, path.name)
                if first:                                          # 앞서 읽힌 판독도 기록에 넣어 다수결에 쓴다
                    row = db.get(r['id'])
                    db.update_cell(r['id'], reads=json.dumps(first + _reads(row), ensure_ascii=False))
                saved.append(r)
    _keep_screen_order([r['id'] for r in saved])
    _complete_text_cells({r['id'] for r in saved})
    return {'kind': 'code', 'cells': saved}


def _stale_run(c, screen):
    """선택된 셀(강사가 지금 치는 중)의 실행번호·출력이 '예전 실행'의 흔적인지 (10-01, 10-02 보완).
    코랩은 실행했던 셀을 지우고 새로 쳐도 예전 [19]와 예전 출력을 그대로 둔다 → 'X.'를 치는 중인 셀이 완성으로 공개되던 문제(#334).
    10-02 보완: 처음엔 '최근 가장 큰 실행번호보다 작으면 예전 실행'으로 봤으나, 강사가 앞 셀을 다시 실행한 뒤 다른 셀을
    클릭(선택)만 해도 걸려 실행된 셀이 공개되지 않음(유방암 수업 #4·#5) → 같은 실행번호로 '내용이 다른' 셀이 이미 저장돼 있을 때만
    (= 그 실행 뒤 내용을 지우고 다시 치는 중). 세 수업 화면 비교에서 예전 방식·규칙 없앰보다 같거나 나음 (CLAUDE.md 5절)"""
    if not c.get('selected') or not str(c.get('exec_count') or '').isdigit():
        return False
    rows = db.query('SELECT ocr_raw FROM cells WHERE exec_count = ? AND class_id IS ?', (str(c['exec_count']), db.current_class_id()))
    thr = config.load()['match_threshold']
    return any(ratio(r['ocr_raw'], c['code']) < thr and 0.9 * covered(r['ocr_raw'], c['code']) < thr for r in rows)


def _complete_text_cells(ids_now):
    """텍스트 셀은 편집 중에만 읽히고 늘 '대기' → 그 뒤(아래) 셀이 저장·갱신되면 강사가 편집을 끝내고 넘어간 것으로 보고 완성 (10-01)"""
    if not ids_now:
        return
    top = max(db.get(i)['position'] for i in ids_now)
    for r in db.query("SELECT id FROM cells WHERE kind = '텍스트' AND status = '대기' AND position < ? AND class_id IS ?",
                      (top, db.current_class_id())):
        if r['id'] not in ids_now:
            db.update_cell(r['id'], status='완성', completed_at=db.now())
            _queue(r['id'])


def _align_on(part):
    """(10-10) 줄 맞춤 규칙 켜기: 설정 tail_align(전체) 또는 align_<part>(bottom·top·vote·short 하나씩)"""
    cfg = config.load()
    return cfg.get('align_' + part, cfg.get('tail_align', False))


def _cut_at(old_raw, c):
    """위가 잘린 셀이 저장된 셀의 몇 번째 줄부터 보이는지 (0부터).
    줄번호가 있으면 그 번호, 없으면(first_line=None) 보이는 코드와 가장 잘 맞는 위치를 찾는다."""
    if c['first_line']:
        return c['first_line'] - 1
    old, n = old_raw.splitlines(), len(c['code'].splitlines())
    return max(range(len(old) or 1), key=lambda k: ratio('\n'.join(old[k:k + n]), c['code']))


_pending = []                        # 한 번만 읽힌 새 셀 후보 (문법 검사를 통과 못 한 판독) [(남은 수명, 셀)]
PENDING_LIFE = 20                    # 몇 화면 동안 두 번째 판독을 기다릴지


def _typing_ok(code):
    """문법이 맞거나, 타이핑 중이라 괄호만 덜 닫힌 코드인지 (열린 괄호를 닫아 보고 검사)"""
    if syntax_ok(code):
        return True
    body = _python_only(code).rstrip().rstrip(',')
    stack = []
    for ch in re.sub(r'#.*', '', body):
        if ch in '([{':
            stack.append({'(': ')', '[': ']', '{': '}'}[ch])
        elif ch in ')]}' and stack and stack[-1] == ch:
            stack.pop()
    return bool(stack) and syntax_ok(body + ''.join(reversed(stack)))


def _confirmed(c):
    """처음 보는 셀을 지금 저장해도 되는지.
    파이썬 문법이 맞으면 바로 저장 → [] 반환. 문법이 깨졌으면(OCR이 크게 틀렸을 수 있음) 비슷한 판독이
    한 번 더 나올 때까지 기다린다 — 확인되면 이전 판독 목록, 아직이면 None.
    (커서·괄호 강조 때문에 한 번 엉터리로 읽힌 판독이 새 셀로 저장되는 것을 막음)"""
    global _pending
    _pending = [(life - 1, p) for life, p in _pending if life > 1]
    if _typing_ok(c['code']) and len(norm(c['code'])) >= 4:
        return []
    for k, (life, p) in enumerate(_pending):
        if max(ratio(p['code'], c['code']), 0.9 * covered(p['code'], c['code'])) >= config.load()['match_threshold']:
            del _pending[k]
            return [{'code': p['code'], 'done': p['complete']}]
    _pending.append((PENDING_LIFE, c))
    return None


def _new_ok(c):
    """처음 보는 셀을 새로 저장해도 되는지 — 위가 잘린 조각은 줄번호로 몇 줄 안 잘린 게 확실할 때만
    (df.info() 출력 29, 30, 31 … 처럼 줄번호로 오인된 출력 조각은 시작이 커서 걸러진다)"""
    return not c['top_cut'] or bool(c['first_line'] and c['first_line'] <= 2)


def _merge_top_cut(old_raw, c):
    """위가 잘린 셀은 저장된 셀의 앞부분(안 보이는 줄)과 이어붙인다."""
    old = old_raw.splitlines()
    head, seen = old[:_cut_at(old_raw, c)], c['code'].splitlines()
    if _align_on('top'):
        # (10-10) 줄번호가 한 줄 어긋나면 저장된 앞부분 끝줄과 보인 첫 줄이 같은 줄 → 겹친 만큼 앞부분에서 뺌
        # (`for i, review in enumerate(...)` 두 번, 신규가치분석 수업 drop_indices 셀)
        for k in range(min(3, len(head), len(seen)), 0, -1):
            a, b = head[-k:], seen[:k]
            if norm(a[0]) and all(ratio(norm(x), norm(y)) >= 0.9 for x, y in zip(a, b)):
                head = head[:-k]
                break
    return '\n'.join(head + seen)


def covered(old, new):
    """저장된 코드(old)가 새로 읽은 코드(new) 안에 얼마나 들어 있는지 — 강사가 이어서 타이핑해 길어진 셀 찾기"""
    a, b = norm(old), norm(new)
    if len(a) < 4 or len(b) < len(a):
        return 0.0
    return sum(m.size for m in difflib.SequenceMatcher(None, a, b).get_matching_blocks()) / len(a)


def _score(c, row):
    if c['top_cut']:
        tail = '\n'.join(row['ocr_raw'].splitlines()[_cut_at(row['ocr_raw'], c):])
        # (10-10) 저장된 뒷부분이 아주 짧으면(`import re` 8글자) 아무 셀 안에나 들어 있어 '이어서 침'으로 오판
        # → `from tqdm import tqdm`이 든 tagged_review 셀 조각이 '특수문자 제거' 셀을 덮어씀. 짧은 뒷부분은 covered를 안 씀
        if _align_on('short') and len(norm(tail)) < 15:
            return ratio(tail, c['code'])
        return max(ratio(tail, c['code']), 0.9 * covered(tail, c['code']))   # 저장된 뒷부분이 새 판독 안에 들어 있으면(이어서 침) 같은 셀
    s = max(ratio(row['ocr_raw'], c['code']), 0.9 * covered(row['ocr_raw'], c['code']))
    if c.get('bottom_cut'):
        # 화면 아래 끝에 걸려 첫 몇 줄만 보이는 셀: 저장 셀의 같은 줄 수만큼 앞부분과 비교 (10-01: 7줄 셀 #328의 첫 줄만 보인 화면이
        # 다른 셀로 저장된 문제). 실행번호가 둘 다 보이는데 다르면 다른 셀
        n = len(c['code'].splitlines())
        old = row['ocr_raw'].splitlines()
        same_run = not (c['exec_count'] and row['exec_count'] and str(c['exec_count']) != str(row['exec_count']))
        if same_run and len(old) > n:
            s = max(s, ratio('\n'.join(old[:n]), c['code']))
    return s


LOOSE = 0.3                          # 순서로 뒷받침될 때 같은 셀로 볼 최소 유사도
EXEC_SAME = 0.8                      # 실행번호가 다른 완성 셀을 그래도 같은 셀(고쳐서 다시 실행)로 볼 최소 유사도


def _other_run(c, r, s):
    """(10-06, 설정 exec_guard) 이미 완성된 셀과 실행번호가 둘 다 보이는데 다르고 글자도 0.8 미만으로만 닮았으면 다른 셀.
    유사도 0.55를 넘는 '확실한 짝'은 실행번호를 안 봐서, 단어가 많이 겹치는 다음 셀이 앞 셀을 덮어쓰던 문제
    ([4] mnist.load_data() ← [6] X_train.shape…, [3] import mnist ← [16] from tensorflow.keras.models import …)"""
    a, b = str(c['exec_count'] or ''), str(r['exec_count'] or '')
    return bool(config.load().get('exec_guard', True) and r['status'] == '완성'
                and a.isdigit() and b.isdigit() and a != b and s < EXEC_SAME)


def _align(cells, cands, done_ok=True):
    """화면 셀 목록과 저장 셀 후보 목록을 순서를 지키며 짝짓는다 (diff처럼). 유사도 합이 가장 큰 짝 → {화면 i: 저장 셀}"""
    m, n = len(cells), len(cands)

    strong = config.load()['match_threshold']

    def s(c, r):                                                   # 막 타이핑을 시작한 '대기' 셀(# 등 몇 글자)은 순서만 맞으면 같은 셀
        just_started = r['status'] == '대기' and len(norm(r['ocr_raw'])) < 6 and not c['top_cut']
        v = max(_score(c, r), LOOSE if just_started else 0.0)
        if v < strong:                                             # 약한 짝의 반대 증거
            if c['exec_count'] and r['exec_count'] and '?' not in (c['exec_count'], r['exec_count']) \
                    and c['exec_count'] != r['exec_count']:
                return 0.0                                         # 실행번호가 다름 = 다른 셀 ([30] h.history.keys ≠ [32] select_dtypes)
            if not done_ok and r['status'] == '완성':
                return 0.0
        elif _other_run(c, r, v):
            return 0.0
        return v
    sc = [[s(c, r) for r in cands] for c in cells]
    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i][j] = max(dp[i - 1][j], dp[i][j - 1],
                           dp[i - 1][j - 1] + sc[i - 1][j - 1] if sc[i - 1][j - 1] >= LOOSE else -1)
    pairs, i, j = {}, m, n
    while i and j:
        if sc[i - 1][j - 1] >= LOOSE and dp[i][j] == dp[i - 1][j - 1] + sc[i - 1][j - 1]:
            pairs[i - 1] = cands[j - 1]
            i, j = i - 1, j - 1
        elif dp[i][j] == dp[i - 1][j]:
            i -= 1
        else:
            j -= 1
    return pairs


def _match(shown, cfg):
    """화면 셀마다 같은 저장 셀을 찾는다 (없으면 None = 새 셀).
    1차: 글자 유사도가 높은 짝 (순서 무관 — 저장 순서가 틀렸어도 찾음).
    2차: 못 찾은 셀은 확실한 짝들 사이 구간에서 저장 순서대로 맞춘다. 한글 주석 OCR이 크게 흔들리거나
         타이핑 중이라 글자가 많이 달라도, 앞뒤 셀 위치로 뒷받침되면 같은 셀로 본다 (중복 저장 방지)."""
    # 지금 수업의 셀하고만 비교 — 수업이 바뀌어도 비슷한 셀(train_test_split·import·compile)이 이전 수업 셀에 덮어써지던 문제 (10-02)
    recent = db.query('SELECT * FROM cells WHERE class_id IS ? ORDER BY position DESC LIMIT 40', (db.current_class_id(),))
    used, out = set(), []
    for c in shown:                                                # 한 화면의 두 셀이 같은 저장 셀로 합쳐지지 않게
        best, score = None, 0.0
        for row in recent:
            if row['id'] not in used:
                s = _score(c, row)
                if s > score and not _other_run(c, row, s):
                    best, score = row, s
        if best and score >= cfg['match_threshold']:
            used.add(best['id'])
            out.append(best)
        else:
            out.append(None)
    if None not in out:
        return out
    free = [r for r in db.cells(current=True) if r['id'] not in used]
    anchors = [i for i, r in enumerate(out) if r is not None]
    if not anchors:                                                # 확실한 짝이 없으면 가장 최근 셀들과 맞춰 봄
        # 근거가 약하니: 완성 셀은 글자가 충분히 닮았을 때만, 대기 셀은 '가장 최근 셀'(지금 치는 중인 셀)만
        # (예전 수업의 오래된 대기 셀에 다른 수업 셀이 덮어써지던 문제, 09-29)
        newest = max((r['position'] for r in free), default=None)
        cands = [r for r in free[-(len(shown) + 2):] if r['status'] == '완성' or r['position'] == newest]
        for i, r in _align(shown, cands, done_ok=False).items():
            out[i] = r
        return out
    # 확실한 짝 사이 구간마다: 위 끝(첫 짝 위) / 사이 / 아래 끝(마지막 짝 아래)
    bounds = [-1] + anchors + [len(shown)]
    for a, b in zip(bounds, bounds[1:]):
        gap = list(range(a + 1, b))
        if not gap:
            continue
        lo = out[a]['position'] if a >= 0 else None
        hi = out[b]['position'] if b < len(shown) else None
        cands = [r for r in free if (lo is None or r['position'] > lo) and (hi is None or r['position'] < hi)]
        if lo is None:
            cands = cands[-(len(gap) + 2):]                        # 위 끝: 첫 짝 바로 앞 몇 개만
        elif hi is None:
            cands = cands[:len(gap) + 2]                           # 아래 끝: 마지막 짝 바로 뒤 몇 개만
        for k, r in _align([shown[i] for i in gap], cands).items():
            out[gap[k]] = r
            free.remove(r)
    return out


def _keep_screen_order(ids):
    """화면에서 위에 보인 셀이 저장 순서에서도 앞에 오게 맞춘다.
    순서가 뒤집힌 두 셀 중 나중에 생긴 셀(id가 큰 셀)을 다른 셀 바로 앞/뒤로 옮긴다."""
    order = [r['id'] for r in db.query('SELECT id FROM cells ORDER BY position')]
    before = list(order)
    for x, y in zip(ids, ids[1:]):
        if order.index(x) < order.index(y):
            continue
        if x > y:                                                  # x(위)가 나중에 생김 → y 바로 앞으로
            order.remove(x)
            order.insert(order.index(y), x)
        else:                                                      # y(아래)가 나중에 생김 → x 바로 뒤로
            order.remove(y)
            order.insert(order.index(x) + 1, y)
    if order != before:
        for pos, cid in enumerate(order, 1):
            db.execute('UPDATE cells SET position = ? WHERE id = ?', (pos, cid))


MAX_READS = 20                       # 셀마다 기억할 판독 수
MINOR = 0.95                         # 완성 셀 판독이 이만큼 같으면 작은 변화 (LLM 다시 안 부름)
CURSOR = '|Il!'                       # 줄 끝에 찍힌 입력 커서로 읽히는 글자


def _grown(old, new):
    """치던 중 판독 → 다 친 판독인지 (10-03): 줄 수가 같고, 바뀐 줄은 모두 '끝이 늘어난' 줄 (나머지 줄은 공백 빼고 같음).
    늘어남 = 옛 줄(끝 커서 뺌)이 새 줄의 앞부분이고 2글자 이상 늘었거나, 마지막 글자만 바뀌며 늘어남(한글 조합 중 '스'→'설명').
    완성 순간이 아직 치는 중이어서(`#DESCR:데이터스|`) 그 상태로 교정된 셀이, 다 친 판독(97% 같음)을 '작은 흔들림'으로 버리던 문제"""
    o, n = old.splitlines(), new.splitlines()
    if len(o) != len(n):
        return False
    grew = False
    for x, y in zip(o, n):
        x, y = norm(x).rstrip(CURSOR), norm(y).rstrip(CURSOR)
        if x == y:
            continue
        if len(x) >= 2 and len(y) > len(x) and (
                (y.startswith(x) and len(y) - len(x) >= 2) or (y.startswith(x[:-1]) and y[len(x) - 1] != x[-1])):
            grew = True
            continue
        return False
    return grew
VOTE_READS = 12                      # 다수결에 쓰는 최근 판독 수
DECAY = 0.85                         # 오래된 판독일수록 표의 무게를 줄임 (강사가 고친 내용은 몇 번 읽히면 이김)


def _reads(row):
    try:
        return json.loads(row.get('reads') or '[]')
    except ValueError:
        return []


def _vote(reads):
    """여러 화면에서 읽은 같은 셀의 판독들 → 줄마다 다수결로 고른 코드.
    - 뼈대는 가장 최근 판독 (줄 수·순서는 최신이 기준 — 강사가 줄을 더했으면 반영)
    - 줄마다 이전 판독들에서 가장 닮은 줄을 모아, 서로 가장 많이 닮은 후보(=여러 번 같게 읽힌 글자)를 고른다
      최근 판독일수록 무게가 크다 → 한 번 튄 OCR 오류는 걸러지고, 강사가 실제로 고친 줄은 몇 번 읽히면 반영
    - 타이핑 중이라 최신 줄이 이전 줄 뒤에 글자가 더 붙은 꼴이면 최신 줄
    - 셀이 완성된 뒤라면 완성 뒤 판독끼리만 비교 (타이핑 중 판독은 버림)"""
    if not reads:
        return ''
    latest = reads[-1]
    # 완성으로 보인 판독이면 완성 판독끼리만, 아직 치는 중이면 최근 판독 전체로 (이어서 친 줄은 아래 '길어진 줄' 규칙이 최신을 지킴)
    pool = [r for r in reads if r['done']] if latest['done'] else reads
    pool = pool[-VOTE_READS:]
    if len(pool) < 2:
        return latest['code']
    lines = latest['code'].split('\n')
    align = _align_on('vote')
    others =[r['code'].split('\n') for r in pool[:-1]]
    out = []
    for i, line in enumerate(lines):
        if not line.strip():
            out.append(line)
            continue
        cands = [(line, 1.0)]
        for age, ol in enumerate(reversed(others), 1):
            # 같은 줄 번호 자리의 줄 (최신 줄이 크게 틀렸어도 이전의 바른 판독이 표를 얻도록 느슨하게), 없으면 근처에서 닮은 줄
            same = ol[i] if i < len(ol) and ol[i].strip() and ratio(ol[i], line) >= 0.3 else None
            # (10-10) 같은 자리 줄이 최신 판독의 바로 위·아래 줄과 더 닮았으면 판독끼리 줄이 한 칸 어긋난 것 → 쓰지 않음
            # (위 잘린 판독마다 앞 빈 줄 수가 달라 `for` 줄이 `if` 자리에서 이겨 `for` 두 번·마지막 줄 사라짐, drop_indices 셀)
            if same is not None and align and any(ratio(same, x) > ratio(same, line) for x in lines[max(0, i - 1):i] + lines[i + 1:i + 2]):
                same = None
            near = [x for x in ol[max(0, i - 2):i + 3] if x.strip() and ratio(x, line) >= 0.6]
            best = same or max(near, key=lambda x: ratio(x, line), default=None)
            if best is not None:
                cands.append((best, DECAY ** age))
        # 글자 기준으로 가장 많이 지지받은 후보 → 글자가 같고 띄어쓰기만 다른 후보들 중에선 가장 자주 읽힌 띄어쓰기
        pick = max({t for t, _ in cands}, key=lambda t: (round(sum(w * ratio(t, o) for o, w in cands), 6),
                                                         sum(w for o, w in cands if o == t), t == line))
        if norm(line).startswith(norm(pick)) and len(norm(line)) > len(norm(pick)):
            pick = line                                            # 이어서 타이핑해 길어진 줄
        out.append(pick)
    return '\n'.join(out)


def _tail_from(old, read, n):
    """아래 잘림 이어붙이기: 저장된 줄(old) 중 몇 번째부터 붙일지 (10-10).
    줄 수(n)로만 자르면 판독이 빈 줄을 하나 빠뜨렸을 때 보인 마지막 줄이 한 번 더 붙음
    (`new_reviews.append(text)` 두 번, 신규가치분석 수업) → 보인 마지막 줄과 같은 저장 줄을 n 근처에서 찾아 그 다음부터"""
    if not _align_on('bottom'):
        return n
    last = next((norm(x) for x in reversed(read.splitlines()) if norm(x)), '')
    if not last:
        return n
    near = [k for k in range(max(0, n - 4), min(len(old), n + 2)) if norm(old[k]) and ratio(norm(old[k]), last) >= 0.8]
    return max(near) + 1 if near else n


def _upsert(c, best, frame):
    status = '완성' if c['complete'] else '대기'
    if best:
        read = _merge_top_cut(best['ocr_raw'], c) if c['top_cut'] else c['code']
        old = best['ocr_raw'].splitlines()
        n = len(read.splitlines())
        # (10-07) 위아래가 모두 잘린 화면(셀 가운데만 보임)도 — 위는 저장된 줄로 채워졌고, 아래도 저장된 줄로 이어붙임
        # (예전엔 위만 잘린 경우만 처리해 27줄 셀이 가운데 화면 하나로 23줄이 되던 문제, 09-29)
        if c.get('bottom_cut') and len(old) > n and ratio('\n'.join(old[:n]), read) >= 0.8:
            read = '\n'.join(read.splitlines() + old[_tail_from(old, read, n):])   # 아래가 잘려 안 보인 줄은 저장된 줄로 이어붙임 (보인 줄이 저장 셀 앞부분과 같을 때만)
        new_status = '완성' if (best['status'] == '완성' or status == '완성') else '대기'
        reads = _reads(best) or [{'code': best['ocr_raw'], 'done': best['status'] == '완성'}]
        # 판독의 done = '이번 화면에서' 완성으로 보였는지 (치는 중 판독은 done=False → 완성 셀 다수결에서 빠짐)
        reads = (reads + [{'code': read, 'done': c['complete']}])[-MAX_READS:]
        # 이미 완성된 셀을 강사가 다시 고치는 중(선택됨·실행 전)이면 기록만 하고 수강생에게 보이는 코드는 그대로 둔다
        # → 실행하거나 다른 셀로 넘어간 뒤(완성으로 보인 판독)에만 갱신 (치다 만 'data.if'가 공개되던 문제, 09-29)
        # (텍스트 셀은 늘 '편집 중'으로 읽혀서 이 규칙을 쓰면 완성 뒤 고친 내용이 반영되지 않음 → 제외)
        editing = best['status'] == '완성' and not c['complete'] and not c.get('text')
        raw = best['ocr_raw'] if editing else _vote(reads)
        changed = norm(raw) != norm(best['ocr_raw'])
        new_status = '완성' if (best['status'] == '완성' or status == '완성') else '대기'
        fields = dict(status=new_status, frame=frame, reads=json.dumps(reads, ensure_ascii=False))
        if c['exec_count']:
            fields['exec_count'] = c['exec_count']
        if c['output']:
            fields['output'] = c['output']
        if c['wide_cut']:
            fields['wide_cut'] = 1
        if new_status == '완성' and best['status'] != '완성':
            fields['completed_at'] = db.now()
        manual = best['fixed_by'] == 'manual'                      # 운영 화면에서 고친 코드는 다시 읽어도 덮어쓰지 않음
        # 이미 완성·교정된 셀의 작은 판독 변화(OCR 흔들림)는 교정본을 그대로 두고 LLM을 다시 부르지 않는다
        # 단, 공개 코드보다 줄 끝만 늘어난 판독(치던 중 → 다 침)은 작은 변화로 보지 않음 — 공개 코드와 비교
        # (공개 코드가 고정된 동안에도 ocr_raw는 계속 바뀌어 ocr_raw와 비교하면 잘린 판독이 끼어듦, 10-03 시험)
        minor = best['status'] == '완성' and ratio(raw, best['ocr_raw']) >= MINOR and not _grown(best['code'] or '', raw)
        if changed and not manual and len(norm(raw)) >= len(norm(best['ocr_raw'])) * 0.8:
            fields.update(ocr_raw=raw, version=best['version'] + 1)
            if not (minor and best['fixed_by'] == 'llm'):
                ec = fields.get('exec_count') or best['exec_count']
                fields['code'] = ocr._close_brackets(raw) if str(ec or '').isdigit() else raw   # finalize와 같은 괄호 닫기
        db.update_cell(best['id'], **fields)
        if not manual and new_status == '완성' and (changed or best['status'] != '완성') and not minor:
            _queue(best['id'])
        return {'id': best['id'], 'action': '갱신' if changed else '같음', 'status': new_status}
    raw = c['code']
    if c['top_cut'] and c['first_line']:                           # 위가 잘린 채 처음 저장: 안 보인 앞줄은 빈 줄로 자리만 둠
        raw = '\n' * (c['first_line'] - 1) + raw                   # (나중에 위까지 보이면 그 줄로 채워짐)
    cid = db.insert_cell(exec_count=c['exec_count'], status=status, kind='텍스트' if c.get('text') else kind_of(c['code']),
                         title=default_title(c['code']), keywords=', '.join(default_keywords(c['code'])),
                         ocr_raw=raw, code=raw, output=c['output'], top_cut=int(c['top_cut']),
                         wide_cut=int(c['wide_cut']), fixed_by='none', frame=frame,
                         completed_at=db.now() if status == '완성' else None,
                         reads=json.dumps([{'code': raw, 'done': status == '완성'}], ensure_ascii=False))
    if status == '완성':
        _queue(cid)
    return {'id': cid, 'action': '새 셀', 'status': status}


IDENT = re.compile(r'[A-Za-z_][A-Za-z0-9_]{2,}')


def _code_part(line):
    """주석(#) 앞 코드 부분 (문자열 속 #은 무시하지 않지만 교정 검사용으로 충분)"""
    return line.split('#', 1)[0]


def _supported(word, pool):
    """LLM이 쓴 식별자가 OCR 판독 어딘가에 비슷하게라도 있었는지 (imoort → import 같은 교정은 인정)"""
    w = word.lower()
    return any(difflib.SequenceMatcher(None, w, x.lower()).ratio() >= 0.6 for x in pool)


def _pair_lines(r_lines, f_lines):
    """OCR 줄과 LLM 줄을 순서를 지키며 닮은 것끼리 짝짓는다 → {OCR 줄 번호: LLM 줄 번호}"""
    def sim(a, b):
        if not a.strip() and not b.strip():
            return 1.0
        v = 1.0 if norm(a) == norm(b) else ratio(a, b)
        return v if v >= 0.3 else -1.0
    m, n = len(r_lines), len(f_lines)
    sc = [[sim(a, b) for b in f_lines] for a in r_lines]
    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i][j] = max(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1] + sc[i - 1][j - 1])
    pairs, i, j = {}, m, n
    while i and j:
        if sc[i - 1][j - 1] >= 0 and dp[i][j] == dp[i - 1][j - 1] + sc[i - 1][j - 1]:
            pairs[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif dp[i][j] == dp[i - 1][j]:
            i -= 1
        else:
            j -= 1
    return pairs


def _noise_line(r, i, alt_lines):
    """LLM이 지운 OCR 줄 r(i번째)이 다른 판독들에 없는 줄인지 (10-07, [LLM 교정 다시 하기]로 #6 커서 줄이 안 고쳐지던 문제)
    — 다른 판독 2개 이상이 그 자리까지 읽었고(줄 수가 i+1보다 많음), 그 근처(±1줄)에 닮은 줄(60%↑)이 하나도 없을 때만"""
    cover = [al for al in alt_lines if len(al) > i + 1]
    if len(cover) < 2:
        return False
    return not any(x.strip() and ratio(x, r) >= 0.6 for al in cover for x in al[max(0, i - 1):i + 2])


def _accept_lines(raw, fixed, alts=()):
    """LLM 교정본을 줄마다 검사해 OCR 오류 교정으로 볼 수 있는 줄만 받는다 (기획: LLM은 OCR 오류만 고침).
    - 줄 구성은 항상 OCR 기준: OCR 줄과 닮은 LLM 줄끼리 짝짓고, LLM이 지운 줄은 OCR 원문 유지, LLM이 더한 줄은 버림
    - 짝지은 줄이라도 코드 부분에 OCR 판독(원문·다른 판독)에 없던 식별자를 새로 넣었으면 OCR 원문 유지
      (예: 앞부분을 못 읽은 '(shape=(1, )))'를 'model2.add(Dense(... input_shape' 로 지어내는 것)
    반환: (최종 코드, OCR 원문을 유지한 줄 수)"""
    r_lines, f_lines = raw.split('\n'), fixed.split('\n')
    pairs = _pair_lines(r_lines, f_lines)
    alt_lines = [a.split('\n') for a in alts]
    out, kept = [], 0
    for i, r in enumerate(r_lines):
        if i not in pairs:
            if r.strip() and _noise_line(r, i, alt_lines):
                out.append('')                                     # (10-07) LLM이 지운 줄이 다른 판독들엔 없음 = OCR이 잘못 끼운 줄
                continue                                           # (빈 줄 위 마우스 커서 'I' 등) → 삭제 인정, 줄번호 자리는 빈 줄로
            out.append(r)
            kept += bool(r.strip())                                # LLM이 지운(또는 크게 바꾼) 줄
            continue
        f = f_lines[pairs[i]]
        if norm(r) == norm(f):
            out.append(f)
            continue
        pool = IDENT.findall(r) + [w for al in alt_lines for w in IDENT.findall('\n'.join(al[max(0, i - 1):i + 2]))]
        new = [w for w in IDENT.findall(_code_part(f)) if not _supported(w, pool)]
        if new or (not r.strip() and f.strip()):                   # 화면에 없던 코드를 지어냄 / 빈 줄을 채움
            out.append(r)
            kept += 1
        else:
            out.append(f)
    return '\n'.join(out), kept


# ── 완성 셀 마무리: LLM 교정 → 수정량·문법 검사 ──────────────────────────────────
def finalize(cid):
    row = db.get(cid)
    if not row:
        return
    if row['kind'] == '텍스트':                                     # 텍스트 셀: 코드 교정·문법 검사 없이 원문, 제목 = 첫 제목 줄(### …)
        db.update_cell(cid, code=row['ocr_raw'] if row['fixed_by'] != 'manual' else row['code'],
                       title=default_title(row['ocr_raw']), keywords='')
        return
    cfg = config.load()
    raw = row['ocr_raw']
    if str(row['exec_count'] or '').isdigit():
        # 실행된 셀(=실행할 때 문법이 맞았음)의 끝에 열린 괄호가 남음 = 마지막 줄 ')'를 OCR이 놓치거나 '2'·'그'로 읽음
        # → 닫는 괄호로 (완성 코드 셀 96개 중 19개, 10-02). 화면마다 고치면 다수결에서 묻혀 효과가 없어 여기서 한 번
        raw = ocr._close_brackets(raw)
    raw, code, title, kws, fixed_by, review = raw, raw, None, None, 'none', None
    if llm.available():
        try:
            alts = []                                              # 다른 판독 (최근 것부터, 서로 다른 것 최대 3개)
            for r in reversed(_reads(row)):
                if r['done'] and norm(r['code']) != norm(raw) and all(norm(r['code']) != norm(a) for a in alts):
                    alts.append(r['code'])
                if len(alts) == 3:
                    break
            img = frame_file(row['frame'])
            try:
                fixed, title, kws = llm.fix_cell(raw, img, alts)
            finally:
                if img is not None and img.name.startswith('_tmp_'):
                    img.unlink(missing_ok=True)
            if ratio(raw, fixed) < cfg['fix_min_ratio']:
                review = 'LLM 교정 폭이 커서 채택하지 않음'
            else:
                code, kept = _accept_lines(raw, fixed, alts)
                fixed_by = 'llm' if code != raw else 'none'
                if kept:
                    review = f'LLM 교정을 받지 않은 줄 {kept}개 (화면에 없는 코드를 넣거나 줄을 바꿈) — OCR 원문 유지'
        except Exception as e:                                    # LLM 실패 → OCR 원문 유지
            review = f'LLM 교정 실패: {type(e).__name__}'
    if not syntax_ok(code):
        review = (review + ' / ' if review else '') + '문법 검사 통과 못 함 (OCR 확인 필요)'
    if row['wide_cut']:
        review = (review + ' / ' if review else '') + '가로 잘림 의심'
    db.update_cell(cid, code=code, fixed_by=fixed_by, review=review, kind=kind_of(code),
                   title=title or default_title(code), keywords=', '.join(kws or default_keywords(code)))
    if review and not keep_frames() and row['frame']:
        keep_review_frame(row['frame'])                            # 검수 필요 → 운영자가 원본 화면을 볼 수 있게 이 화면만 남김


def _worker():
    while True:
        cid = _jobs.get()
        with _qlock:
            _queued.discard(cid)                                   # 처리 중에 또 바뀌면 다시 줄 설 수 있게
        try:
            finalize(cid)
        except Exception as e:
            print('finalize error', cid, e)
        finally:
            _jobs.task_done()


threading.Thread(target=_worker, daemon=True).start()


def wait_idle():
    _jobs.join()


def refix():
    """키를 나중에 넣었거나 한도에 걸린 경우: LLM 교정이 안 된 완성 셀을 다시 교정 대기열에 넣는다 (수동 수정한 셀은 제외)."""
    if not llm.available():
        return 0
    ids = [r['id'] for r in db.query("SELECT id FROM cells WHERE status = '완성' AND fixed_by = 'none'")]
    for cid in ids:
        _queue(cid)
    return len(ids)


# ── 학생 요청 ─────────────────────────────────────────────────────────────
def _public(c):
    return dict({k: c[k] for k in ('id', 'position', 'title', 'code', 'kind', 'review', 'say', 'output')},
                hard=c['id'] in db.hard_ids())                     # 수강생 '어려워요' 체크 (10-12)


def _keyword_score(q, c):
    words = [w for w in re.split(r'[\s,.!?]+', q.lower()) if len(w) >= 2]
    hay = f"{c['title']} {c['keywords']} {c['code']}".lower()
    return sum(w in hay for w in words) / max(1, len(words))


def find(mode, text=None, image=None):
    cells = db.cells(visible_only=True)
    if not cells:
        return {'error': '아직 저장된 강사 코드가 없습니다.'}
    if mode == 'image':
        parsed = ocr.parse(image)
        mine = [c for c in parsed['cells'] if c['code'].strip()]
        if not mine:
            return {'error': '화면에서 코드 셀을 찾지 못했습니다. 코드가 보이게 한 뒤 다시 눌러 주세요.'}
        text, mode = mine[-1]['code'], 'code'                    # 화면의 마지막 셀 = 학생의 현재 위치
    if not text or not text.strip():
        return {'error': '코드나 질문을 입력하세요.'}

    cur = db.current_class_id()
    mine = [c for c in cells if c['class_id'] == cur]
    if mine and mode == 'code' and max(ratio(text, c['code']) for c in mine) > 0.3:
        cells = mine                                               # 지금 수업에서 찾히면 지금 수업 안에서만
    if mode == 'code':
        scored = []
        for c in cells:
            tail = text[-max(len(c['code']) * 2, 200):]          # 여러 셀을 붙여넣어도 마지막 부분 기준
            scored.append((max(ratio(text, c['code']), ratio(tail, c['code'])), c))
    else:
        ids = []
        if llm.available():
            try:
                ids = llm.rank(text, cells)
            except Exception:
                ids = []
        if ids:
            order = {i: n for n, i in enumerate(ids)}
            scored = [(1 - order[c['id']] * 0.1, c) for c in cells if c['id'] in order]
        else:
            scored = [(_keyword_score(text, c), c) for c in cells]
    floor = 0.3 if mode == 'code' else 0.0                         # 자연어는 한 단어만 맞아도 후보
    scored = sorted([s for s in scored if s[0] > floor], key=lambda s: (-s[0], -s[1]['position']))[:3]
    if not scored:
        return {'error': '일치하는 강사 코드를 찾지 못했습니다.'}

    found = scored[0][1]
    nxt = next((c for c in cells if c['position'] > found['position'] and c['kind'] != '확인용'
                and c['class_id'] == found['class_id']), None)     # 다음 코드는 같은 수업 안에서만
    locked = False
    if nxt and config.load()['lock_latest_copy']:
        newest = max(c['position'] for c in db.cells())            # 대기 셀 포함 가장 최근
        locked = nxt['position'] == newest
    return {'found': _public(found), 'score': round(scored[0][0], 2),
            'next': _public(nxt) if nxt else None, 'locked': locked,
            'others': [_public(c) for _, c in scored[1:]]}


def explain(code):
    best = max(db.cells(visible_only=True), key=lambda c: ratio(code, c['code']), default=None)
    say = best['say'] if best and ratio(code, best['code']) >= 0.5 else None
    if say:
        return {'source': '강사 설명', 'text': say, 'cell': _public(best)}
    if llm.available():
        try:
            return {'source': 'AI 설명', 'text': llm.explain(code)}
        except Exception as e:
            return {'source': '없음', 'text': f'AI 설명을 만들지 못했습니다 ({type(e).__name__}).'}
    return {'source': '없음', 'text': '강사 설명이 없는 코드입니다. AI 설명은 서버에 LLM 키를 등록하면 사용할 수 있습니다 (키등록.bat).'}
