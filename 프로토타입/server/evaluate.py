"""수집 결과(정답 코드 서버) ↔ 완성 노트북(.ipynb) 비교 보고서.
실행: python evaluate.py "완성파일.ipynb" ["완성파일2.ipynb" …]   → data/report_날짜.md, data/report_날짜.csv
(10-02: 노트북 여러 개를 한 번에 — 한 번에 여러 수업을 수집한 DB를 수업 노트북들 전체와 비교, 노트북별 결과도 따로.
 텍스트 셀(마크다운)은 노트북 코드 셀과 비교하지 않고 개수만 적음)

측정
1) 셀 찾기: 노트북 코드 셀 중 수집된 셀과 짝지어진 비율(재현율), 수집 셀 중 노트북에 있는 비율(정밀도)
2) 글자 정확도: 짝지어진 셀의 문자 오류율(CER) — 공백 포함 / 공백 무시, 완전 일치 비율, 들여쓰기 일치율
3) 순서: 수집 순서가 노트북 순서와 맞는 비율
4) 다음 코드 받기 모의 시험: 노트북 셀에 오타를 넣거나 앞부분만 잘라 찾기 → 내 위치·다음 코드가 맞는지
※ 완성 파일은 수업 후 최종본이라 수업 중 화면에 없던 셀·수정된 셀이 섞일 수 있다 → 재현율은 실제보다 낮게 나올 수 있음"""
import csv
import difflib
import json
import random
import re
import sys
from datetime import datetime
from pathlib import Path

import config
import db
import pipeline

random.seed(0)


def load_notebook(path):
    nb = json.loads(Path(path).read_text(encoding='utf-8'))
    out = []
    for c in nb['cells']:
        if c.get('cell_type') != 'code':
            continue
        src = c['source'] if isinstance(c['source'], str) else ''.join(c['source'])
        src = '\n'.join(l.rstrip() for l in src.strip('\n').splitlines())
        if src.strip():
            out.append(src)
    return out


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(truth, got):
    return levenshtein(truth, got) / max(1, len(truth))


def indent_match(truth, got):
    t, g = truth.splitlines(), got.splitlines()
    sm = difflib.SequenceMatcher(None, [l.strip() for l in t], [l.strip() for l in g])
    same = total = 0
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):
            if t[a + k].strip():
                total += 1
                same += (len(t[a + k]) - len(t[a + k].lstrip())) == (len(g[b + k]) - len(g[b + k].lstrip()))
    return same / total if total else None


def match(truths, cells, threshold=0.6):
    """노트북 셀 ↔ 수집 셀 1:1 짝짓기 (유사도 높은 쌍부터)"""
    pairs = sorted(((pipeline.ratio(t, c['code']), i, j) for i, t in enumerate(truths) for j, c in enumerate(cells)),
                   reverse=True)
    ti, cj, out = set(), set(), {}
    for s, i, j in pairs:
        if s < threshold:
            break
        if i not in ti and j not in cj:
            ti.add(i); cj.add(j); out[i] = (j, s)
    return out


def typo(code):
    """식별자 하나에서 글자 두 개 순서를 바꿔 오타를 만든다"""
    words = [m for m in re.finditer(r'[A-Za-z_]{4,}', code)]
    if not words:
        return code
    m = random.choice(words)
    w = m.group()
    k = random.randrange(1, len(w) - 1)
    return code[:m.start()] + w[:k - 1] + w[k] + w[k - 1] + w[k + 1:] + code[m.end():]


def _order_notebooks(paths, cells):
    """노트북들을 수업 순서(수집 셀에서 그 노트북 셀들이 나온 위치의 중앙값)대로 정렬 — 끌어다 놓은 순서와 상관없이"""
    def where(path):
        t = load_notebook(path)
        pos = sorted(cells[j]['position'] for j, _ in match(t, cells).values())
        return pos[len(pos) // 2] if pos else float('inf')
    return sorted(paths, key=where)


def main(nb_paths):
    if isinstance(nb_paths, (str, Path)):
        nb_paths = [nb_paths]
    all_cells = db.cells(visible_only=True)
    cells = [c for c in all_cells if c['kind'] != '텍스트']        # 텍스트 셀은 코드 셀 비교에서 뺌
    n_text = len(all_cells) - len(cells)
    nb_paths = _order_notebooks(nb_paths, cells) if len(nb_paths) > 1 else nb_paths
    truths, src = [], []                                           # src: 노트북 셀마다 (노트북 이름, 그 노트북 안 번호)
    for path in nb_paths:
        t = load_notebook(path)
        truths += t
        src += [(Path(path).stem, k + 1) for k in range(len(t))]
    waiting = [c for c in db.cells() if c['status'] != '완성']
    m = match(truths, cells)
    rows = []
    for i, t in enumerate(truths):
        if i in m:
            j, s = m[i]
            g = cells[j]['code']
            rows.append(dict(nb=f'{src[i][0]} 셀 {src[i][1]}', book=src[i][0], cell_id=cells[j]['id'], sim=round(s, 3), cer=round(cer(t, g), 4),
                             cer_nospace=round(cer(re.sub(r'\s+', '', t), re.sub(r'\s+', '', g)), 4),
                             exact=t.strip() == g.strip(), indent=indent_match(t, g),
                             review=cells[j]['review'] or '', truth=t, got=g))
        else:
            rows.append(dict(nb=f'{src[i][0]} 셀 {src[i][1]}', book=src[i][0], cell_id=None, truth=t))
    got = [r for r in rows if r['cell_id']]
    n_t, n_c = len(truths), len(cells)
    avg = lambda k: sum(r[k] for r in got) / len(got) if got else 0
    ind = [r['indent'] for r in got if r['indent'] is not None]

    # 순서
    seq = [m[i][0] for i in sorted(m)]
    order = sum(seq[k] < seq[k + 1] for k in range(len(seq) - 1)) / max(1, len(seq) - 1)

    # 다음 코드 받기 모의 시험 (노트북 셀 i를 학생이 친 코드로 가정)
    id_of = {i: cells[m[i][0]]['id'] for i in m}
    tests = {'오타 1개': lambda t: typo(t), '앞 절반만 침': lambda t: '\n'.join(t.splitlines()[:max(1, len(t.splitlines()) // 2)])}
    sim = {}
    for name, f in tests.items():
        hit_pos = hit_next = n = 0
        for i in sorted(m):
            r = pipeline.find('code', f(truths[i]))
            if r.get('error'):
                n += 1
                continue
            n += 1
            hit_pos += r['found']['id'] == id_of[i]
            nxt = next((k for k in sorted(m) if k > i and cells[m[k][0]]['kind'] != '확인용'), None)
            want = id_of[nxt] if nxt is not None else None
            hit_next += (r['next']['id'] if r['next'] else None) == want
        sim[name] = (hit_pos / max(1, n), hit_next / max(1, n), n)

    stamp = datetime.now().strftime('%Y%m%d_%H%M')
    md = config.DATA / f'report_{stamp}.md'
    pct = lambda x: f'{x * 100:.1f}%'
    lines = [
        f'# 수집 정확도 보고서 ({datetime.now():%Y-%m-%d %H:%M})', '',
        f'- 완성 노트북 {len(nb_paths)}개 (수업 순서): ' + ', '.join(f'`{Path(p).name}`' for p in nb_paths) + f' — 코드 셀 {n_t}개',
        f'- 수집: 학생 공개(완성) 코드 셀 {n_c}개 · 텍스트 셀 {n_text}개(비교 제외) · 대기 셀 {len(waiting)}개 · 처리한 화면 {db.query("SELECT COUNT(*) n FROM frames")[0]["n"]}장',
        f'- LLM 교정: {"사용" if any(c["fixed_by"] == "llm" for c in cells) else "사용 안 함 (규칙 기반)"}', '',
        '| 지표 | 값 | 뜻 |', '|---|---|---|',
        f'| 셀 재현율 | {pct(len(got) / max(1, n_t))} ({len(got)}/{n_t}) | 노트북 셀 중 수집해서 짝지은 비율 (수업 중 안 보여 준 셀이 있으면 낮게 나옴) |',
        f'| 셀 정밀도 | {pct(len(got) / max(1, n_c))} ({len(got)}/{n_c}) | 수집 셀 중 노트북 셀과 짝지어진 비율 (나머지 = 삭제된 셀·확인용·잘못 나뉜 셀) |',
        f'| 문자 오류율 (공백 포함) | {pct(avg("cer"))} | 짝지은 셀 평균, 낮을수록 좋음 |',
        f'| 문자 오류율 (공백 무시) | {pct(avg("cer_nospace"))} | 글자 자체를 얼마나 잘 읽었는지 |',
        f'| 완전 일치 | {pct(sum(r["exact"] for r in got) / max(1, len(got)))} | 그대로 복사해도 되는 셀 비율 |',
        f'| 들여쓰기 일치 | {pct(sum(ind) / max(1, len(ind)))} | 줄 단위 |',
        f'| 검수 필요 표시 | {pct(sum(bool(r["review"]) for r in got) / max(1, len(got)))} | 짝지은 셀 중 |',
        f'| 순서 일치 | {pct(order)} | 수집 순서가 노트북 순서와 같은 비율 |',
    ]
    for name, (p, n2, n) in sim.items():
        lines.append(f'| 다음 코드 받기 — {name} | 내 위치 {pct(p)} · 다음 코드 {pct(n2)} | 모의 시험 {n}건 |')
    if len(nb_paths) > 1:                                          # 노트북별
        lines += ['', '## 노트북별', '', '| 노트북 | 코드 셀 | 짝지은 셀 | 재현율 | 문자 오류율(공백 무시) | 완전 일치 |', '|---|---|---|---|---|---|']
        for p in nb_paths:
            b = Path(p).stem
            mine = [r for r in rows if r['book'] == b]
            ok = [r for r in mine if r['cell_id']]
            lines.append(f'| {b} | {len(mine)} | {len(ok)} | {pct(len(ok) / max(1, len(mine)))} | '
                         f'{pct(sum(r["cer_nospace"] for r in ok) / len(ok)) if ok else "-"} | {sum(r["exact"] for r in ok)} |')
    lines += ['', '## 글자 오류가 큰 셀 (상위 10)', '']
    for r in sorted(got, key=lambda r: -r['cer'])[:10]:
        lines += [f'### 노트북 셀 {r["nb"]} ↔ 수집 #{r["cell_id"]} (오류율 {pct(r["cer"])}{", 검수 필요" if r["review"] else ""})',
                  '```diff'] + [l for l in difflib.unified_diff(r['truth'].splitlines(), r['got'].splitlines(),
                                                                  '정답', '수집', lineterm='', n=0)][2:][:30] + ['```', '']
    miss = [r for r in rows if not r['cell_id']]
    lines += ['## 수집하지 못한 노트북 셀', ''] + [f'- 셀 {r["nb"]}: `{r["truth"].splitlines()[0][:70]}`' for r in miss] + ['']
    extra = [c for j, c in enumerate(cells) if j not in {v[0] for v in m.values()}]
    lines += ['## 노트북에 없는 수집 셀', ''] + [f'- #{c["id"]} ({c["kind"]}): `{c["code"].splitlines()[0][:70] if c["code"] else ""}`' for c in extra]
    md.write_text('\n'.join(lines), encoding='utf-8')

    with open(config.DATA / f'report_{stamp}.csv', 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['nb', 'book', 'cell_id', 'sim', 'cer', 'cer_nospace', 'exact', 'indent', 'review'], extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print('보고서:', md)


if __name__ == '__main__':
    # run_evaluate.bat: bat 위에 끌어다 놓으면 인자로, 더블클릭이면 창에 끌어다 놓은 경로를 입력으로 받는다
    # 여러 개를 한꺼번에 끌어다 놓아도 됨 (10-02: 4개를 놓으면 경로를 하나로 붙여 '파일을 찾을 수 없습니다'로 끝나던 문제)
    nbs = [a.strip().strip('"') for a in sys.argv[1:] if a.strip()]
    if not nbs:
        print('완성 노트북(.ipynb) 파일을 이 창에 끌어다 놓고 Enter를 누르세요. (여러 개를 한꺼번에 놓아도 됩니다)')
        line = input('파일: ')
        nbs = [a or b for a, b in re.findall(r'"([^"]+)"|(\S+\.ipynb)', line)]
    if not nbs:
        sys.exit('파일이 없어 끝냅니다.')
    missing = [nb for nb in nbs if not Path(nb).exists()]
    if missing:
        sys.exit('파일을 찾을 수 없습니다: ' + ', '.join(missing))
    print(f'비교 중: 노트북 {len(nbs)}개 (셀이 많으면 몇 분 걸릴 수 있음)')
    main(nbs)
