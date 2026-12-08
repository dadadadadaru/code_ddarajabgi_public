"""LangChain LLM: OCR 오탈자 교정·셀 제목, 자연어 셀 찾기, 코드 설명.
제공자는 config의 llm_provider — 'gemini'(기본, 무료 등급, 키 GOOGLE_API_KEY) 또는 'anthropic'(키 ANTHROPIC_API_KEY).
키가 없으면 available()이 False → 서버는 규칙 기반으로만 동작한다."""
import base64
import json
import os
import re
import threading
import time

import config

_llm = None
_gate = threading.Lock()
_last_call = 0.0

KEY_ENV = {'gemini': ('GOOGLE_API_KEY', 'GEMINI_API_KEY'), 'anthropic': ('ANTHROPIC_API_KEY', 'ANTHROPIC_AUTH_TOKEN')}


def provider():
    return config.load()['llm_provider']


def model_name():
    cfg = config.load()
    return cfg['gemini_model'] if cfg['llm_provider'] == 'gemini' else cfg['model']


def _key():
    return next((os.environ[k] for k in KEY_ENV.get(provider(), ()) if os.environ.get(k)), None)


def available():
    return bool(_key())


def _model():
    global _llm
    if _llm is None:
        if provider() == 'gemini':
            from langchain_google_genai import ChatGoogleGenerativeAI
            _llm = ChatGoogleGenerativeAI(model=model_name(), google_api_key=_key(), max_retries=2)
        else:
            from langchain_anthropic import ChatAnthropic
            _llm = ChatAnthropic(model=model_name(), max_tokens=8000)
    return _llm


def _invoke(content):
    """무료 등급 분당 한도(llm_rpm)를 넘지 않게 호출 간격을 둔다."""
    global _last_call
    with _gate:
        gap = 60.0 / max(1, config.load()['llm_rpm'])
        wait = _last_call + gap - time.time()
        if wait > 0:
            time.sleep(wait)
        _last_call = time.time()
    return _model().invoke(content)


def _text(msg):
    meta = msg.response_metadata
    if meta.get('stop_reason') == 'refusal' or str(meta.get('finish_reason', '')).upper() in ('SAFETY', 'PROHIBITED_CONTENT'):
        raise RuntimeError('모델이 응답을 거절함')
    c = msg.content
    if isinstance(c, str):
        return c
    return ''.join(b.get('text', '') for b in c if isinstance(b, dict) and b.get('type') == 'text')


def _json(text):
    a, b = text.find('{'), text.rfind('}')
    return json.loads(text[a:b + 1])


FIX = """다음은 강의 화면(코랩)을 OCR로 읽은 파이썬 코드 셀입니다. OCR 오류만 고쳐 주세요.

규칙:
- 잘못 읽힌 글자만 고칩니다 (예: RunnableLamoda → RunnableLambda, Iambda → lambda, 한글 주석의 깨진 글자).
- 로직, 변수명, 함수명, 줄 수, 줄 순서, 들여쓰기는 바꾸지 않습니다. 강사 코드에 실제 실수가 있어 보여도 그대로 둡니다.
- 어떤 글자인지 확신할 수 없으면 원문 그대로 둡니다.
- 줄 앞의 '-', '·' 처럼 공백 표시 점이 잘못 읽힌 기호는 지웁니다.
- 화면 이미지가 함께 주어지면, OCR이 헷갈린 글자를 확인하는 참고용으로만 씁니다. 이미지에 보이더라도 OCR 원문에 없는 줄을 추가하거나 다른 셀의 코드를 가져오지 않습니다.

JSON 하나로만 답하세요: {{"code": "교정한 코드", "title": "수강생이 찾을 때 쓸 한국어 한 줄 제목 (20자 안팎)", "keywords": ["키워드", ...]}}

OCR 원문 (여러 화면의 판독을 줄마다 다수결로 모은 것):
```
{raw}
```
{alts}"""

ALTS = """
참고 — 같은 셀을 다른 화면에서 읽은 판독 (OCR이 화면마다 조금씩 다르게 읽음. 어떤 글자가 맞는지 판단하는 데만 쓰고, 줄을 더하거나 빼지 마세요):
{items}"""

EXPLAIN = """코딩을 처음 배우는 수강생에게 아래 파이썬 코드를 설명해 주세요.
- 전체가 하는 일 1~2문장, 핵심 줄 설명, 처음 보는 문법이 있으면 짧게 풀이
- 강사 설명이 주어지면 그 내용을 우선으로 삼고, 강사가 말하지 않은 내용을 지어내지 마세요.
- 한국어, 10줄 이내

{say}코드:
```
{code}
```"""

RANK = """수강생이 수업 중 강사 코드 셀을 찾고 있습니다. 질문에 가장 맞는 셀 id를 최대 3개, 맞는 순서대로 고르세요.
맞는 셀이 없으면 빈 목록을 주세요. JSON 하나로만 답하세요: {{"ids": [id, ...]}}

질문: {query}

셀 목록 (id | 제목 | 코드 첫 줄):
{cells}"""


def fix_cell(raw, image_path=None, alts=()):
    """OCR 글자를 고친다. image_path(그 셀이 보인 화면)가 있으면 글자 확인용으로 같이 보내고,
    alts(같은 셀의 다른 판독 몇 개)가 있으면 참고로 같이 보낸다."""
    from langchain_core.messages import HumanMessage
    extra = ALTS.format(items='\n'.join(f'```\n{a}\n```' for a in alts)) if alts else ''
    content = [{'type': 'text', 'text': FIX.format(raw=raw, alts=extra)}]
    if image_path and os.path.exists(image_path):
        b64 = base64.b64encode(open(image_path, 'rb').read()).decode()
        content.append({'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{b64}'}})
    r = _json(_text(_invoke([HumanMessage(content=content)])))
    return r['code'].rstrip('\n'), r.get('title', '').strip(), [str(k) for k in r.get('keywords', [])]


def explain(code, say=None):
    s = f'강사 설명:\n{say}\n\n' if say else ''
    return _text(_invoke(EXPLAIN.format(code=code, say=s))).strip()


def rank(query, cells):
    rows = '\n'.join(f"{c['id']} | {c['title']} | {c['code'].strip().splitlines()[0][:60] if c['code'].strip() else ''}"
                     for c in cells)
    ids = _json(_text(_invoke(RANK.format(query=query, cells=rows)))).get('ids', [])
    return [int(i) for i in ids if re.fullmatch(r'\d+', str(i))]


# ── 복습 교보재·퀴즈·채점 (수강생 웹 화면) ─────────────────────────────────────
# 원칙: 코드는 쓰지 않는다 — 셀 번호 고르기, 설명, 문제 문장만. 교보재·퀴즈에 나오는 코드는 서버가 DB에서 붙인다.
REVIEW = """오늘 수업에서 모은 강사 코드 셀 목록입니다. 코딩 입문 수강생의 복습 교보재를 만듭니다.

할 일:
1. 중요 코드 셀을 최대 {n}개 고르세요. 그날 수업의 핵심이면서, **이전 수업부터 자주 쓰인 코드**(자주 쓰임 점수가 높은 셀)를 우선합니다.
   주석만 있는 셀이나 값만 확인하는 셀은 피하세요.
2. summary: 오늘 수업 흐름을 한국어 2~3문장으로.
3. 고른 셀마다 explain: 그 코드가 하는 일을 입문자용 한국어 1~2문장으로. 코드에 없는 내용을 지어내지 마세요.

코드를 새로 쓰거나 고치지 말고, 셀은 id로만 가리키세요.
JSON 하나로만 답하세요: {{"summary": "...", "items": [{{"id": 3, "explain": "..."}}]}}

셀 목록:
{cells}"""

QUIZ = """아래는 오늘 복습 교보재의 중요 코드 셀입니다. 코딩 입문 수강생용 데일리 퀴즈 6문항을 만드세요.
- choice 2문항: 셀 코드를 보여 주고 "이 코드가 하는 일" 등을 묻는 4지선다. choices 4개, answer = 정답 번호(0부터)
- explain 2문항: 셀 코드를 보여 주고 무엇을 하는지 설명하게 함. model_answer = 모범 답 1~2문장
- write 2문항: 코드 없이 기능만 설명하고 그 코드를 직접 쓰게 함 (정답은 그 셀 코드 — 짧은 셀을 고르세요). question에 코드를 쓰지 마세요.
문제는 보여 주는 셀 코드만으로 풀 수 있어야 합니다. 코드를 새로 쓰지 말고 cell_id로 셀을 가리키세요.
{hard}JSON 하나로만 답하세요: {{"questions": [{{"type": "choice", "cell_id": 3, "question": "...", "choices": ["...", "...", "...", "..."], "answer": 0}},
 {{"type": "explain", "cell_id": 5, "question": "...", "model_answer": "..."}}, {{"type": "write", "cell_id": 7, "question": "..."}}]}}

셀:
{cells}"""

GRADE = """코딩 입문 수강생의 퀴즈 답을 확인합니다. 점수는 매기지 않습니다.
문제 유형: {kind}
문제: {question}
관련 강사 코드:
```
{code}
```
{truth_label}:
```
{truth}
```
수강생 답:
```
{answer}
```
판단 기준:
- write(코드 작성): 글자·변수명·방식이 달라도 **같은 결과(기능)**면 정답입니다. 오타 한두 글자라도 실행하면 오류가 나면 오답입니다.
- explain(설명): 모범 답과 핵심 뜻이 같으면 정답입니다. 표현이 달라도 됩니다.
explanation: 정답이면 한 문장으로 확인해 주세요.
오답이면 **힌트만** 한국어 1~3문장으로 주세요. 수강생이 스스로 다시 생각해서 고칠 수 있게 하는 것이 목적입니다.
- 정답 내용·정답 코드·숫자 값·함수 이름 등 **답 자체를 말하지 마세요**. "모범 답", "정답 코드"라는 말도 쓰지 마세요.
- 수강생 답에서 빠졌거나 틀린 **부분이 어디인지**만 가리키세요. 예: "괄호 안의 두 번째 인자가 무슨 역할인지도 생각해 보세요", "3번째 줄을 실행하면 어떤 오류가 날지 확인해 보세요"
JSON 하나로만 답하세요: {{"correct": true, "explanation": "..."}}"""


def _cells_text(cells, scores=None, lines=8):
    out = []
    for c in cells:
        head = f"[id {c['id']}] {c['title']}" + (f" (자주 쓰임 점수 {scores.get(c['id'], 0)})" if scores is not None else '')
        body = '\n'.join(c['code'].splitlines()[:lines])
        out.append(f"{head}\n```\n{body}\n```")
    return '\n\n'.join(out)


def pick_review(cells, scores, n):
    return _json(_text(_invoke(REVIEW.format(n=n, cells=_cells_text(cells, scores)))))


EXPLAIN_ALL = """오늘 수업에서 모은 강사 코드 셀들입니다. 코딩 입문 수강생의 복습 교보재에 넣을 설명을 씁니다.
셀마다 explain: 그 코드가 하는 일을 입문자용 한국어 1~2문장으로. 코드에 없는 내용을 지어내지 마세요.
주석만 있는 셀은 무엇을 하려는 단계인지, 값만 확인하는 셀은 무엇을 확인하는지 쓰세요.
코드를 새로 쓰거나 고치지 말고, 셀은 id로만 가리키세요.
JSON 하나로만 답하세요: {{"items": [{{"id": 3, "explain": "..."}}]}}

셀 목록:
{cells}"""


def explain_cells(cells, batch=10):
    """(10-13) 교보재의 모든 코드 셀 설명 — 셀 10개씩 나눠 호출, {셀 id: 설명} (목록에 없는 id는 버림)"""
    out, ok = {}, {c['id'] for c in cells}
    for k in range(0, len(cells), batch):
        part = cells[k:k + batch]
        r = _json(_text(_invoke(EXPLAIN_ALL.format(cells=_cells_text(part, lines=12)))))
        for it in r.get('items', []):
            if str(it.get('id', '')).isdigit() and int(it['id']) in ok:
                out[int(it['id'])] = str(it.get('explain', ''))
    return out


def make_quiz(cells, hard_ids=()):
    # (10-12) 수강생이 '어려워요' 체크한 셀은 셀마다 1문항 이상 (6문항 안에서 먼저 채움)
    hard = (f"수강생이 '어려워요'로 체크한 셀(id {', '.join(map(str, hard_ids))})은 셀마다 반드시 1문항 이상 만드세요.\n" if hard_ids else '')
    return _json(_text(_invoke(QUIZ.format(cells=_cells_text(cells, lines=12), hard=hard)))).get('questions', [])


def grade_answer(kind, question, code, truth, answer):
    label = '정답 코드' if kind == 'write' else '모범 답'
    return _json(_text(_invoke(GRADE.format(kind=kind, question=question, code=code, truth_label=label,
                                            truth=truth, answer=answer))))
