// 사이드 패널 — 로컬 서버(정답 코드 서버)에 물어본다
const SERVER = 'http://localhost:8765';
let mode = 'next';                       // 'next' 다음 코드 받기 | 'explain' 코드 설명
const $ = (id) => document.getElementById(id);
const out = $('out');

$('tabNext').onclick = () => setMode('next');
$('tabExplain').onclick = () => setMode('explain');
$('run').onclick = () => (mode === 'next' ? findByText($('input').value) : explain($('input').value));
$('capture').onclick = captureTab;

function setMode(m) {
  mode = m;
  $('tabNext').classList.toggle('on', m === 'next');
  $('tabExplain').classList.toggle('on', m === 'explain');
  $('capture').style.display = m === 'next' ? '' : 'none';
  $('hint').style.display = m === 'next' ? '' : 'none';
  $('input').placeholder = m === 'next'
    ? '내가 친 코드를 붙여넣거나, 자연어로 입력하세요 (예: Runnable 불러오기 할거야)'
    : '설명이 필요한 코드를 붙여넣으세요';
  out.innerHTML = '';
}

async function call(path, body) {
  const r = await fetch(SERVER + path, {
    method: body ? 'POST' : 'GET',
    headers: { 'Content-Type': 'application/json' },
    body: body ? JSON.stringify(body) : undefined,
  });
  return r.json();
}

async function checkServer() {
  try {
    const s = await call('/api/status');
    $('server').textContent = `서버 연결됨 · 강사 코드 ${s.visible}개` + (s.capturing ? ' · 수집 중' : '');
    $('server').className = 'ok';
  } catch (e) {
    $('server').textContent = '서버에 연결할 수 없음 — 수집 PC에서 서버(run_server.bat)를 켜 주세요';
    $('server').className = 'bad';
  }
}

function looksLikeCode(s) { return /[=()\[\]:]|import |def |\n/.test(s); }

async function findByText(q) {
  if (!q.trim()) return show(note('코드나 질문을 입력하세요.', 'err'));
  show(note('찾는 중…'));
  showFound(await call('/api/find', { mode: looksLikeCode(q) ? 'code' : 'text', text: q }));
}

// [현재 화면으로 찾기]
// 1순위: 코랩 페이지 안의 코드 글자를 직접 읽음 (OCR 없음 — 정확·즉시, 서버 OCR 부담 없음) → '내 코드'로 찾기
// 2순위(예비): 코랩이 아니거나 글자를 못 읽으면 예전처럼 화면 캡처 → 서버 OCR
async function captureTab() {
  show(note('현재 화면을 읽는 중…'));
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (tab && /^https:\/\/colab\.research\.google\.com\//.test(tab.url || '')) {
      const [res] = await chrome.scripting.executeScript({ target: { tabId: tab.id }, func: readColabCode });
      const code = res && res.result && res.result.code;
      if (code && code.trim()) {
        const r = await call('/api/find', { mode: 'code', text: code });
        showFound(r);
        if (!r.error) out.prepend(note(`코랩에서 코드를 직접 읽었어요 (${res.result.which})`));
        return;
      }
    }
  } catch (e) {
    console.warn('코랩 글자 직접 읽기 실패 → 화면 캡처로', e);
  }
  try {                                                     // 예비: 화면 캡처 → OCR
    const win = await chrome.windows.getCurrent();
    const image = await chrome.tabs.captureVisibleTab(win.id, { format: 'png' });
    showFound(await call('/api/find', { mode: 'image', image }));
  } catch (e) {
    show(note('화면을 읽지 못했습니다: ' + e.message, 'err'));
  }
}

// 코랩 탭 안에서 실행되는 함수 (다른 변수를 쓸 수 없음 — 이 함수만 페이지로 보내짐)
// 코랩 구조 (09-29 공개 노트북으로 확인): 코드 셀 = .cell.code, 편집 중 셀 = .focused
//   편집 안 하는 셀: pre.monaco-colorized 에 코드 (innerText = 줄바꿈·들여쓰기 그대로)
//   편집 중 셀: 편집기(.monaco-editor)의 .view-line 줄들 (세로 위치 style.top 순서로 정렬해야 함)
// 고를 셀: 화면에 보이는 코드 셀 중 편집 중인 셀, 없으면 화면에 보이는 마지막 코드 셀 (내용 있는 것)
function readColabCode() {
  const text = (cell) => {
    const lines = [...cell.querySelectorAll('.monaco-editor .view-line')];
    if (lines.length) {
      return lines.sort((a, b) => parseFloat(a.style.top) - parseFloat(b.style.top))
        .map((l) => l.textContent.replace(/ /g, ' ')).join('\n');
    }
    const pre = cell.querySelector('pre.monaco-colorized');
    return pre ? pre.innerText.replace(/ /g, ' ').replace(/\n$/, '') : '';
  };
  const visible = [...document.querySelectorAll('.cell.code')].filter((c) => {
    const r = c.getBoundingClientRect();
    return r.bottom > 0 && r.top < window.innerHeight && r.height > 0;
  }).map((c) => ({ c, code: text(c) })).filter((x) => x.code.trim());
  const focused = visible.find((x) => x.c.classList.contains('focused'));
  const pick = focused || visible[visible.length - 1];
  return pick ? { code: pick.code, which: focused ? '편집 중인 셀' : '화면의 마지막 셀' } : null;
}

function showFound(r) {
  if (r.error) return show(note(r.error, 'err'));
  const nodes = [card('여기까지 하셨죠?', r.found, false, false)];
  if (r.next) nodes.push(card('다음 코드', r.next, true, r.locked));
  else nodes.push(note('아직 다음 코드가 없어요. 강사가 다음 셀을 치면 여기서 받을 수 있어요.'));
  if (r.others && r.others.length) nodes.push(note('다른 후보: ' + r.others.map((c) => `#${c.id} ${c.title}`).join(' / ')));
  show(...nodes);
}

async function explain(code) {
  if (!code.trim()) return show(note('설명이 필요한 코드를 붙여넣으세요.', 'err'));
  show(note('설명을 만드는 중…'));
  const r = await call('/api/explain', { code });
  const d = document.createElement('div');
  d.className = 'card';
  d.append(line(r.source === '강사 설명' ? '강사 설명' : r.source === 'AI 설명' ? 'AI 설명 (강사 설명 아님)' : '설명', 'label'),
           line(r.text, r.source === '강사 설명' ? 'say' : 'ai'));
  show(d);
}

function card(label, cell, withCopy, locked) {
  const d = document.createElement('div');
  d.className = 'card';
  const text = cell.kind === '텍스트';                       // 강사 텍스트 셀(마크다운) — 코드 셀이 아님
  const head = document.createElement('div');                // 머리 줄: 왼쪽 '여기까지 하셨죠?'·'다음 코드', 오른쪽 위 [어려워요]
  head.className = 'head';
  head.append(line(label, 'label'));
  if (!text) head.append(hardButton(cell));
  d.append(head, line(`#${cell.id}  ${cell.title}`, 'title'));
  if (text) d.append(line('📝 텍스트 셀입니다 — 코랩에서 [+ 텍스트]로 텍스트 셀을 만든 뒤 붙여넣으세요 (코드 셀에 붙이면 실행 오류)', 'warn'));
  const pre = document.createElement('pre');
  pre.textContent = cell.code;
  d.append(pre);
  if (cell.review) d.append(line('⚠ 자동 인식이 불확실한 셀입니다 — 강사 화면과 한 번 비교해 주세요', 'warn'));
  if (withCopy) {
    const b = document.createElement('button');
    b.className = 'copy';
    b.textContent = locked ? '강사가 다음 셀로 넘어가면 복사할 수 있어요' : '복사';
    b.disabled = locked;
    b.onclick = async () => {
      try { await navigator.clipboard.writeText(cell.code); b.textContent = text ? '복사됨 — 코랩 텍스트 셀에 붙여넣기(Ctrl+V)' : '복사됨 — 코랩에 붙여넣기(Ctrl+V)'; }
      catch (e) { b.textContent = '복사 실패: ' + e.message; }
    };
    d.append(b);
    if (locked) d.append(line('지금 강사가 치고 있는 코드예요. 따라 칠 수 있다면 직접 쳐 보세요.', 'lock'));
  }
  if (cell.say) d.append(line('강사 설명: ' + cell.say, 'say'));
  return d;
}

// [어려워요] 체크 (10-12) — 다시 누르면 취소. 체크한 셀은 수업 흐름에 '어려워요' 표시, 데일리 퀴즈에 문제로 들어감
function hardButton(cell) {
  const b = document.createElement('button');
  const paint = () => {
    b.className = 'hard' + (cell.hard ? ' on' : '');
    b.textContent = cell.hard ? '✔ 어려워요' : '어려워요';
    b.title = cell.hard ? '다시 누르면 취소' : '체크하면 이 코드가 데일리 퀴즈에 나와요';
  };
  b.onclick = async () => {
    try {
      const r = await call('/api/hard', { cell_id: cell.id, on: !cell.hard });
      if (r.error) throw new Error(r.error);
      cell.hard = r.hard;
      paint();
    } catch (e) { b.textContent = '저장 실패: ' + e.message; }
  };
  paint();
  return b;
}

function line(text, cls) { const p = document.createElement('div'); p.className = cls; p.textContent = text; return p; }
function note(text, cls) { return line(text, cls || 'hint'); }
function show(...nodes) { out.innerHTML = ''; out.append(...nodes); }

checkServer();
setInterval(checkServer, 5000);
