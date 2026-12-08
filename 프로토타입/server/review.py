"""복습 교보재·데일리 퀴즈 (수강생 웹 화면용).
원칙 (기획서): 교보재·퀴즈에 나오는 코드는 **DB에 저장된 강사 코드 그대로**. LLM은 셀 번호 고르기·설명·문제 문장만 쓴다.
- 교보재 = 하루 수업 한 편: 오늘 흐름 요약 + 중요 코드 카드(코드는 DB, 설명은 LLM)
  중요 코드 = 그날 핵심이면서 **이전 수업부터 자주 쓰인** 코드 단어가 많이 든 셀 (자주 쓰임 점수)
- 퀴즈 = 중요 코드로 3유형 × 2문항: 코드→기능 객관식 / 코드→기능 서술 / 기능→손코딩
  채점은 점수 없이, 틀리면 **내 답과 정답이 어떻게 다른지 설명**. 손코딩은 기능이 같으면 정답.
LLM 키가 없으면 규칙 기반으로 만든다 (설명·서술형 판단은 비어 있거나 '판단 보류')."""
import difflib
import json
import keyword
import random
import re

import db
import llm

N_ITEMS = 5                          # 교보재 중요 코드 수 (셀이 적으면 줄어듦)
WORD = re.compile(r'[A-Za-z_][A-Za-z0-9_]+')
COMMON = set(keyword.kwlist) | {'self', 'print', 'True', 'False', 'None', 'data', 'df', 'x', 'y'}


# ── 날짜별 셀 ──────────────────────────────────────────────────────────────
def day_of(cell):
    return (cell.get('completed_at') or cell.get('created_at') or '')[:10]


def days():
    """수업 날짜 목록 (최근 날짜가 앞) + 셀 수·교보재·퀴즈 유무"""
    cells = db.cells(visible_only=True)
    out = {}
    for c in cells:
        out.setdefault(day_of(c), 0)
        out[day_of(c)] += 1
    made_r = {r['day'] for r in db.query('SELECT day FROM reviews')}
    made_q = {r['day'] for r in db.query('SELECT day FROM quizzes')}
    return [{'day': d, 'cells': n, 'review': d in made_r, 'quiz': d in made_q} for d, n in sorted(out.items(), reverse=True)]


def cells_of(day):
    return [c for c in db.cells(visible_only=True) if day_of(c) == day]


def lesson(day):
    cells = cells_of(day)
    newest = max((c['position'] for c in db.cells()), default=None)   # 대기 셀 포함 가장 최근 (복사 잠금용)
    names = {k['id']: k['name'] for k in db.classes()}
    hard = db.hard_ids()
    return {'day': day, 'newest_position': newest,
            'cells': [dict(_card(c, hard), status=c['status'], position=c['position'], class_id=c['class_id'],
                           class_name=names.get(c['class_id'], '')) for c in cells]}


def _card(c, hard=None):
    hard = db.hard_ids() if hard is None else hard
    return dict({k: c[k] for k in ('id', 'title', 'code', 'kind', 'review', 'say')}, hard=c['id'] in hard)   # hard = '어려워요' 체크 (10-12)


# ── 자주 쓰임 점수 ─────────────────────────────────────────────────────────
def _words(code):
    """코드 부분(주석 제외)의 이름들: read_csv, fit, Dense, train_test_split …"""
    body = '\n'.join(l.split('#', 1)[0] for l in code.splitlines())
    body = re.sub(r'(["\']).*?\1', '', body)                      # 문자열 안 글자는 빼고
    return {w for w in WORD.findall(body) if w not in COMMON and not w.isdigit()}


def usage_scores(day):
    """셀마다 '자주 쓰임 점수' = 셀 속 코드 이름들이 이전 수업 날짜들에서 쓰인 횟수(×2) + 그날 다른 셀에서 쓰인 횟수.
    이전 기록이 없으면(수집 초기) 그날 기준으로만 매겨진다."""
    all_cells = [c for c in db.cells(visible_only=True) if day_of(c) <= day]
    prev_days = {}                                                 # 이름 → 쓰인 이전 날짜 집합
    for c in all_cells:
        if day_of(c) < day:
            for w in _words(c['code']):
                prev_days.setdefault(w, set()).add(day_of(c))
    today = [c for c in all_cells if day_of(c) == day]
    today_cnt = {}
    for c in today:
        for w in _words(c['code']):
            today_cnt[w] = today_cnt.get(w, 0) + 1
    return {c['id']: sum(2 * len(prev_days.get(w, ())) + (today_cnt[w] - 1) for w in _words(c['code'])) for c in today}


# ── 교보재 ─────────────────────────────────────────────────────────────────
def get_review(day):
    r = db.query('SELECT * FROM reviews WHERE day = ?', (day,))
    return _serve_review(r[0]) if r else None


def all_reviews():
    return [_serve_review(r) for r in db.query('SELECT * FROM reviews ORDER BY day')]


def _serve_review(r):
    """저장된 교보재에 셀 코드를 DB에서 붙여 돌려준다 (코드는 항상 현재 DB 원본)
    (10-13) 카드는 중요 코드만이 아니라 **그 편(날짜)의 모든 셀**(수업 흐름과 같은 목록·순서) — 중요 코드는 important=True로 표시.
    저장된 items = [{id, explain, score, important}] (10-13 전에 만든 교보재는 중요 코드 5개뿐 → 그 셀만 중요·설명 있음)"""
    saved = json.loads(r['items'])
    imp = {it['id'] for it in saved if it.get('important', True)}
    expl = {it['id']: it.get('explain', '') for it in saved}
    score = {it['id']: it.get('score') for it in saved}
    hard = db.hard_ids()
    items = [dict(_card(c, hard), explain=expl.get(c['id'], ''), important=c['id'] in imp,
                  score=score.get(c['id']) if c['id'] in imp else None) for c in cells_of(r['day'])]
    return {'day': r['day'], 'summary': r['summary'], 'items': items, 'n_important': sum(i['important'] for i in items),
            'by': r['by'], 'created_at': r['created_at']}


def build_review(day):
    cells = [c for c in cells_of(day) if c['kind'] not in ('확인용', '텍스트') and c['code'].strip()]   # 텍스트 셀은 코드 카드에서 뺌
    if not cells:
        return {'error': '이 날짜에 교보재를 만들 강사 코드가 없습니다.'}
    clean = [c for c in cells if not c['review']]                  # '검수 필요'(자동 인식 불확실) 셀은 교보재·퀴즈에서 뺌
    if len(clean) >= 2:                                            # (믿을 셀이 너무 적을 때만 어쩔 수 없이 포함)
        cells = clean
    scores = usage_scores(day)
    n = min(N_ITEMS, len(cells))
    by, summary, items = 'rule', '', []
    if llm.available():
        try:
            r = llm.pick_review(cells, scores, n)
            ok = {c['id'] for c in cells}
            items = [{'id': int(i['id']), 'explain': str(i.get('explain', ''))} for i in r.get('items', [])
                     if str(i.get('id', '')).isdigit() and int(i['id']) in ok][:n]   # LLM은 목록에 있는 셀 번호만
            summary, by = str(r.get('summary', '')), 'llm'
        except Exception as e:
            print('review llm error', e)
    if not items:                                                  # 규칙: 자주 쓰임 점수 높은 셀
        top = sorted(cells, key=lambda c: -scores.get(c['id'], 0))[:n]
        items = [{'id': c['id'], 'explain': ''} for c in top]
        summary = summary or ('오늘 수업 흐름: ' + ' → '.join(c['title'] for c in cells))
    pos = {c['id']: c['position'] for c in cells}
    items.sort(key=lambda i: pos[i['id']])                         # 수업 순서대로
    for i in items:
        i['score'] = scores.get(i['id'], 0)
        i['important'] = True
    # (10-13) 나머지 코드 셀(값 확인·검수 필요 포함, 텍스트 셀 제외)도 AI 설명 — 교보재에 모든 셀을 카드로 보여 줌
    picked = {i['id'] for i in items}
    rest = [c for c in cells_of(day) if c['id'] not in picked and c['kind'] != '텍스트' and c['code'].strip()]
    more = {}
    if rest and llm.available():
        try:
            more = llm.explain_cells(rest)
        except Exception as e:
            print('review explain llm error', e)
    items += [{'id': c['id'], 'explain': more.get(c['id'], ''), 'score': scores.get(c['id'], 0), 'important': False} for c in rest]
    db.execute('INSERT OR REPLACE INTO reviews (day, summary, items, by, created_at) VALUES (?, ?, ?, ?, ?)',
               (day, summary, json.dumps(items, ensure_ascii=False), by, db.now()))
    return get_review(day)


# ── 퀴즈 ───────────────────────────────────────────────────────────────────
def get_quiz(day, reveal=False):
    r = db.query('SELECT * FROM quizzes WHERE day = ?', (day,))
    if not r:
        return None
    qs, hard = [], db.hard_ids()
    for k, q in enumerate(json.loads(r[0]['questions'])):
        c = db.get(q['cell_id'])
        if not c:
            continue
        item = {'index': k, 'type': q['type'], 'question': q['question'], 'cell_id': q['cell_id'],
                'hard': q['cell_id'] in hard}                      # '어려워요' 체크한 셀의 문제 (10-12)
        if q['type'] in ('choice', 'explain'):
            item['code'] = c['code']                               # 문제로 보여 주는 코드 = DB 원본
        if q['type'] == 'choice':
            item['choices'] = q['choices']
        qs.append(item)
    return {'day': day, 'questions': qs, 'by': r[0]['by']}


def build_quiz(day):
    rv = get_review(day) or build_review(day)
    if rv.get('error'):
        return rv
    cells = [{'id': i['id'], 'title': i['title'], 'code': i['code']} for i in rv['items'] if i['important']]   # 퀴즈 재료 = 중요 코드 (교보재 카드는 10-13부터 모든 셀)
    # (10-12) 수강생이 '어려워요' 체크한 그날 코드 셀도 퀴즈에 넣는다 — 교보재 중요 코드에 없어도, '검수 필요'여도 (직접 고른 셀)
    hard = [c for c in cells_of(day) if c['id'] in db.hard_ids() and c['kind'] not in ('확인용', '텍스트') and c['code'].strip()]
    have = {c['id'] for c in cells}
    cells = [{'id': c['id'], 'title': c['title'], 'code': c['code']} for c in hard if c['id'] not in have] + cells
    hard_ids = [c['id'] for c in hard]
    questions, by = [], 'rule'
    if llm.available():
        try:
            ok = {c['id'] for c in cells}
            for q in llm.make_quiz(cells, hard_ids):
                t, cid = q.get('type'), q.get('cell_id')
                if t not in ('choice', 'explain', 'write') or not str(cid).isdigit() or int(cid) not in ok:
                    continue
                item = {'type': t, 'cell_id': int(cid), 'question': str(q.get('question', ''))}
                if t == 'choice':
                    ch = [str(x) for x in q.get('choices', [])][:4]
                    a = q.get('answer')
                    if len(ch) < 2 or not isinstance(a, int) or not 0 <= a < len(ch):
                        continue
                    item.update(choices=ch, answer=a)
                if t == 'explain':
                    item['model_answer'] = str(q.get('model_answer', ''))
                questions.append(item)
            by = 'llm' if questions else 'rule'
        except Exception as e:
            print('quiz llm error', e)
    if not questions:
        questions = _rule_quiz(cells)
    asked = {q['cell_id'] for q in questions}
    for c in cells:                                                # '어려워요' 셀이 빠졌으면 서술 문제를 하나씩 더함 (반드시 나오게)
        if c['id'] in hard_ids and c['id'] not in asked:
            questions.append({'type': 'explain', 'cell_id': c['id'], 'question': '어려워요로 체크한 코드예요. 이 코드가 무엇을 하는지 한두 문장으로 쓰세요.',
                              'model_answer': c['title']})
    db.execute('INSERT OR REPLACE INTO quizzes (day, questions, by, created_at) VALUES (?, ?, ?, ?)',
               (day, json.dumps(questions, ensure_ascii=False), by, db.now()))
    return get_quiz(day)


def _rule_quiz(cells):
    """LLM 없을 때: 제목으로 만드는 단순 문제"""
    rnd = random.Random(len(cells))
    qs = []
    for c in cells[:2]:
        others = [o['title'] for o in cells if o['id'] != c['id']][:3]
        ch = others + [c['title']]
        rnd.shuffle(ch)
        qs.append({'type': 'choice', 'cell_id': c['id'], 'question': '이 코드가 하는 일은?', 'choices': ch, 'answer': ch.index(c['title'])})
    for c in cells[2:4] or cells[:1]:
        qs.append({'type': 'explain', 'cell_id': c['id'], 'question': '이 코드가 무엇을 하는지 한두 문장으로 쓰세요.', 'model_answer': c['title']})
    short = sorted(cells, key=lambda c: len(c['code']))[:2]
    for c in short:
        qs.append({'type': 'write', 'cell_id': c['id'], 'question': f"다음 기능의 코드를 쓰세요: {c['title']}"})
    return qs


def grade(day, index, answer):
    """채점: 점수 없이 정답 여부 + 내 답과 정답이 어떻게 다른지 설명. correct=None 은 판단 보류(LLM 없음 등)"""
    r = db.query('SELECT * FROM quizzes WHERE day = ?', (day,))
    if not r:
        return {'error': '퀴즈가 없습니다.'}
    qs = json.loads(r[0]['questions'])
    if not 0 <= index < len(qs):
        return {'error': '문항 번호가 잘못됐습니다.'}
    q = qs[index]
    c = db.get(q['cell_id'])
    if q['type'] == 'choice':
        ok = str(answer) == str(q['answer'])
        return {'correct': ok, 'answer_text': q['choices'][q['answer']],      # 오답이면 화면에서 [정답 보기]로만 보임
                'explanation': '' if ok else '다른 보기를 다시 골라 보세요.'}
    if not str(answer).strip():
        return {'error': '답을 입력하세요.'}
    truth = c['code'] if q['type'] == 'write' else q.get('model_answer', '')
    out = {'answer_code': c['code'] if q['type'] == 'write' else None, 'model_answer': q.get('model_answer')}
    if llm.available():
        try:
            g = llm.grade_answer(q['type'], q['question'], c['code'], truth, str(answer))
            return dict(out, correct=bool(g.get('correct')), explanation=str(g.get('explanation', '')))
        except Exception as e:
            print('grade llm error', e)
    # 규칙: 공백만 다르면 정답. 그 밖은 판단 보류 (기능이 같을 수 있어 글자 차이로 오답 처리하지 않음 — 기획 원칙)
    if q['type'] == 'write' and re.sub(r'\s+', '', str(answer)) == re.sub(r'\s+', '', c['code']):
        return dict(out, correct=True, explanation='강사 코드와 같습니다.')
    if q['type'] == 'write':                                       # 힌트만: 정답 내용은 말하지 않고 내 답에서 다른 줄 번호만
        mine = [l.strip() for l in str(answer).splitlines()]
        sm = difflib.SequenceMatcher(None, [l.strip() for l in c['code'].splitlines()], mine)
        bad = sorted({j + 1 for tag, _, _, j1, j2 in sm.get_opcodes() if tag in ('replace', 'insert') for j in range(j1, j2)})
        missing = any(tag == 'delete' for tag, *_ in sm.get_opcodes())
        hint = (f" 내 답의 {', '.join(map(str, bad[:8]))}번째 줄을 다시 확인해 보세요." if bad else '') + \
               (' 빠진 줄이 있는지도 생각해 보세요.' if missing else '')
        return dict(out, correct=None, explanation='자동 판단 보류 (LLM 없음) — 기능이 같으면 정답입니다.' + hint)
    return dict(out, correct=None, explanation='자동 판단 보류 (LLM 없음) — 내 설명을 다시 읽어 보고 [정답 보기]로 확인해 보세요.')
