"""코랩 화면 모양으로 셀 찾기 (OCR 전에, 이미지로).
- 메인 기준: 셀 왼쪽 대괄호 [ ] / [7] — 코드 셀마다 하나, 셀 맨 윗줄 옆. 괄호 안에 잉크가 있으면 실행된 셀.
- 보조 근거: 셀 테두리 상자의 왼쪽 세로선 — 셀의 위·아래 범위. 실행 중(괄호 대신 회전 아이콘)이거나
  수집 영역에 괄호가 빠졌을 때는 상자만으로 셀을 잡는다.
- 텍스트(마크다운) 셀·PPT에는 괄호도 상자도 없어서 여기서 걸러진다.
좌표는 ocr.prepare()가 만든 흑백(확대) 이미지 기준."""
import numpy as np
import cv2

INK = 170            # 이보다 어두우면 글자·괄호 잉크
LINE = 240           # 이보다 어두우면 테두리 선 후보 (흰 배경 255)
SELECTED = 140       # 테두리가 이보다 어두우면 선택된 셀 (10-07: 195 → 140 — 9개 묶음 측정에서 파란 테두리 70~110, 회색 테두리 150~230이고
                     # 회색이 190대에 가장 많아 195 기준이면 회색 테두리 대부분을 '선택됨'으로 잘못 봄. 완성 기준 'exec'에서 드러남)


def _bracket_side(comp):
    """잘라낸 부품(0/1 배열)이 '[' 이면 'L', ']' 이면 'R', 아니면 None"""
    # 가장자리의 흐린 번짐 열은 뗀다 — 잉크가 세로로 30% 미만이고 위·아래 끝(가로획)에 잉크가 없는 열 (10-07: 작은 글씨에서
    # '[' 왼쪽에 밝기 166짜리 열이 붙어 세로획이 왼쪽 1/3 밖으로 밀려 괄호로 안 보임 → 그 화면의 셀이 통째로 버려짐)
    hh = comp.shape[0]
    e = max(1, hh // 8)
    def faint(c):
        return comp[:, c].mean() < 0.3 and not (comp[:e, c].any() and comp[-e:, c].any())
    while comp.shape[1] > 2 and faint(0):
        comp = comp[:, 1:]
    while comp.shape[1] > 2 and faint(comp.shape[1] - 1):
        comp = comp[:, :-1]
    h, w = comp.shape
    if h < 8 or w < 2 or w > h * 0.6:
        return None
    cols = comp.mean(0)
    top, bot = comp[:max(1, h // 8)].any(0), comp[-max(1, h // 8):].any(0)
    mid = comp[h // 4: h - h // 4]
    third = max(1, w // 3)
    half = max(third, (w + 1) // 2)                                # 세로획은 왼쪽(오른쪽) 절반 안 — 작은 글씨는 획이 두 열에 걸쳐 흐려짐 (10-07)
    left_full, right_full = cols[:half].max() >= 0.85, cols[-half:].max() >= 0.85
    if top.mean() < 0.6 or bot.mean() < 0.6:                       # 위·아래 가로 끝이 있어야 함
        return None
    if left_full and mid[:, -third:].mean() < 0.15:
        return 'L'
    if right_full and mid[:, :third].mean() < 0.15:
        return 'R'
    return None


def brackets(gray):
    """셀 왼쪽 실행 괄호 [ ] 목록: dict(x0, y0, x1, y1, executed) — 위에서 아래 순"""
    ink = (gray < INK).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    L, R = [], []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if not 8 <= h <= 80:
            continue
        side = _bracket_side(lab[y:y + h, x:x + w] == i)
        if side:
            (L if side == 'L' else R).append((x, y, w, h))
    out = []
    for x, y, w, h in L:
        pair = [r for r in R if abs(r[1] - y) <= max(2, h * 0.15) and abs(r[3] - h) <= h * 0.25
                and h * 0.4 <= r[0] - (x + w) <= h * 3]
        if not pair:
            continue
        # 짝 ']'는 '['와 높이가 같다 — 괄호 안 숫자 '1'(세리프)이 ']'처럼 보여도 키가 작아서 밀린다
        rx, ry, rw, rh = min(pair, key=lambda r: (abs(r[3] - h), -r[0]))
        # 셀 왼쪽 괄호는 그 줄의 맨 왼쪽 — 코드 속 df['a'] 같은 괄호는 왼쪽에 줄번호·글자가 있다
        margin = max(3 * h, 40)
        if ink[y:y + h, max(0, x - margin):x].any():
            continue
        inside = ink[y + 2:y + h - 2, x + w + 1:rx - 1]
        out.append(dict(x0=int(x), y0=int(y), x1=int(rx + rw), y1=int(y + h),
                        executed=bool(inside.size and inside.sum() >= max(4, h // 2))))
    # 같은 열(x)에 있는 괄호만 — 가장 많이 모인 열 기준
    if out:
        xs = [b['x0'] for b in out]
        col = max(xs, key=lambda x: sum(abs(v - x) <= 12 for v in xs))
        out = [b for b in out if abs(b['x0'] - col) <= 12]
    return sorted(out, key=lambda b: b['y0'])


def boxes(gray, min_len):
    """셀 테두리 상자: 왼쪽 세로선이 가장 길게 이어진 x 열에서 세로 구간들 → dict(left, top, bottom, right)"""
    h, w = gray.shape
    line = gray < LINE
    best_x, best = None, 0
    for x in range(0, w // 2):
        col = line[:, x]
        runs = _runs(col)
        total = sum(b - a for a, b in runs if b - a >= min_len)
        if total > best:
            best_x, best = x, total
    if best_x is None:
        return []
    # 세로선이 이어진 옆 칸들(두께 1~3px)을 합쳐 구간을 구한다
    col = line[:, best_x] | line[:, min(w - 1, best_x + 1)] | line[:, max(0, best_x - 1)]
    out = []
    for a, b in _runs(col):
        if b - a < min_len:
            continue
        # 상자 폭: 위·아래 테두리 가로선의 오른쪽 끝 중 긴 쪽 (위 테두리는 도구 막대에 끊길 수 있음)
        right = None
        for y in list(range(max(0, a - 12), min(h, a + 12))) + list(range(max(0, b - 12), min(h, b + 12))):
            r = _runs(line[y, best_x:])
            if r and r[0][0] <= 12 and r[0][1] - r[0][0] > w * 0.3:
                right = max(right or 0, best_x + r[0][1])
        # 가로 테두리를 못 찾아도(위아래가 다 잘린 긴 셀 등) 상자로 둔다 — 셀로 인정할지는 괄호·줄번호로 정함
        # 선택된(강사가 작업 중인) 셀은 테두리가 진한 파랑 → 흑백에서 어두움 (선택 안 된 회색 테두리 ≈ 210~230)
        edge = gray[a + 10:max(a + 11, b - 10), best_x:best_x + 3].min(1)
        selected = bool(edge.size and np.median(edge) < SELECTED)
        out.append(dict(left=int(best_x), top=int(a), bottom=int(b), right=int(right or w - 1), selected=selected))
    return out


def divider(gray, box):
    """상자 안에서 코드와 출력을 가르는 첫 가로선의 y (없으면 None)"""
    l, r = box['left'] + 4, box['right'] - 4
    if r - l < 50:
        return None
    for y in range(box['top'] + 8, box['bottom'] - 8):
        row = gray[y, l:r] < LINE
        if row.mean() > 0.6:
            return int(y)
    return None


def _runs(mask):
    """True가 이어진 구간 [(시작, 끝)]"""
    m = np.concatenate([[0], mask.astype(np.int8), [0]])
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def detect(gray, line_h):
    """gray: 흑백 numpy 배열, line_h: 글자 높이(px) 대략값 → dict(brackets, boxes)"""
    return {'brackets': brackets(gray), 'boxes': boxes(gray, int(line_h * 2))}


# ── 주피터 (주피터랩 4·노트북 7, 클래식 노트북) ──────────────────────────────────
# 코랩과 다른 점: 셀 왼쪽 표시가 입력 칸 '밖'에 [3]: / In [3]: 로 붙고(선택 안 된 셀은 반투명 연회색),
# 출력 왼쪽에도 [3]: 가 붙는다. 테두리 대신 입력 칸 배경색이 페이지와 조금 다르다(밝은 테마 약 7, 어두운 테마 약 16).
# 선택된 셀은 셀 왼쪽에 파란 세로 막대(주피터랩) / 파랑·초록 왼쪽 테두리(클래식).
BORDER_DIFF = 12     # 입력 칸 테두리선: 페이지 배경과 이만큼 이상 다름 (밝은 테마 약 27, 어두운 테마 약 70)
BAR_DIFF = 40        # 선택 막대: 페이지 배경과 이만큼 이상 진함


def colon_after(gray, b):
    """괄호 ] 바로 오른쪽에 콜론(:)이 있는지 — 주피터 표시 [3]: 와 코랩 [3] 을 가른다"""
    h = b['y1'] - b['y0']
    reg = gray[b['y0']:b['y1'], b['x1'] + 1:b['x1'] + 1 + h] < INK
    if not reg.size:
        return False
    n, _, st, _ = cv2.connectedComponentsWithStats(reg.astype(np.uint8), 8)
    dots = [s for s in st[1:] if s[2] <= h * 0.4 and s[3] <= h * 0.4 and s[4] >= 2]
    return len(dots) >= 2 and any(abs(a[0] - c[0]) <= 3 and abs(a[1] - c[1]) >= h * 0.25 for a in dots for c in dots)


def jupyter_boxes(gray, unit):
    """주피터 입력 칸(코드 편집 영역) 목록: dict(left, top, bottom, right, selected) — 위에서 아래 순.
    입력 칸 왼쪽 테두리선 = 세로로 길게 이어지는 열 중, 구간 맨 위에 가로 테두리선(윗변)이 있는 열.
    (선택 막대는 윗변이 없고, 표 줄무늬는 테두리가 없다)"""
    H, W = gray.shape
    page = int(np.bincount(gray.ravel()).argmax())
    diff = np.abs(gray.astype(np.int16) - page)
    # 입력 칸 배경(채움)과 테두리를 가른다: 채움 = 배경 다음으로 흔한 약간 다른 밝기 (밝은 테마 약 8, 어두운 테마 약 16)
    near = diff[(diff >= 3) & (diff <= 30)]
    fill = int(np.bincount(near).argmax()) if near.size else 0
    line = diff >= max(BORDER_DIFF, fill + max(6, fill // 2))     # 밝은 테마 약 17, 어두운 테마 약 24 (테두리는 22~70)
    min_len = int(unit * 1.5)

    def runs_at(x):
        col = line[:, x] | line[:, min(W - 1, x + 1)]
        return [(a, b) for a, b in _runs(col) if b - a >= min_len]

    def has_top(x, a):                                             # 윗변: 구간 맨 위 근처 가로줄이 오른쪽으로 길게 이어짐
        for y in range(max(0, a - 2), min(H, a + 3)):
            r = _runs(line[y, x:])
            if r and r[0][0] <= 3 and r[0][1] - r[0][0] > W * 0.25:
                return True
        return False

    score = [sum(b - a for a, b in runs_at(x)) for x in range(W // 2)]
    best = max(score, default=0)
    if best < min_len:
        return []
    # 입력 칸은 노트북에서 가장 왼쪽 상자 (출력 표·마크다운 표는 입력 칸과 같거나 더 오른쪽에서 시작)
    cands = sorted(x for x in sorted(range(W // 2), key=lambda x: -score[x])[:40] if score[x] >= best * 0.3)
    left = next((x for x in cands if sum(has_top(x, a) for a, _ in runs_at(x)) * 2 >= len(runs_at(x))), None)
    if left is None:
        return []
    # 편집 중인 칸의 파란 테두리는 회색 테두리보다 1px 더 번진다 → 근처 몇 px 중 가장 많은 칸에 걸친 열
    left = max(range(left, min(W // 2, left + 4)), key=lambda x: (score[x], -x))
    while left > 0 and score[left - 1] >= score[left] * 0.9:      # 두께 2~3px 테두리의 가장 왼쪽
        left -= 1
    out = []
    for a, b in runs_at(left):
        ends = []                                                  # 윗변(맨 위 몇 줄 중 가장 긴 가로줄)의 끝 = 오른쪽 끝
        for y in range(max(0, a - 2), min(H, a + 3)):
            r = _runs(line[y, left:])
            if r and r[0][0] <= 3:
                ends.append(r[0][1])
        right = left + max(ends) if ends and max(ends) > W * 0.25 else W - 1
        # 선택된 셀: 칸 왼쪽(표시 [3]: 보다 더 왼쪽 포함)에 칸 높이 전체를 덮는 진한 세로 막대
        sel = False
        for x in range(max(0, left - int(unit * 10)), max(0, left - 2)):
            seg = diff[a + 1:b - 1, x] >= BAR_DIFF
            if seg.size and seg.mean() >= 0.95:
                sel = True
                break
        # jupyter=True: 입력 칸에는 코드만 있다 (출력은 칸 밖) → 코랩식 코드/출력 경계선 찾기를 하지 않음
        out.append(dict(left=left, top=int(a), bottom=int(b), right=int(right), selected=sel, jupyter=True))
    return out
