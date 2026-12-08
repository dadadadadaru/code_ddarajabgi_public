const $ = (id) => document.getElementById(id);
const api = (path, body, method) =>
  fetch(path, body || method ? { method: method || 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) } : undefined)
    .then((r) => r.json());
const log = (msg) => { $('log').textContent = `[${new Date().toLocaleTimeString()}] ${msg}\n` + $('log').textContent; };

async function refreshStatus() {
  const s = await api('/api/status');
  $('st-cap').textContent = s.capturing ? '자동 수집 중' : '수집 꺼짐';
  $('st-cap').className = 'pill' + (s.capturing ? ' on' : '');
  $('st-llm').textContent = s.llm ? `LLM 교정: ${s.model}` : 'LLM 없음 (규칙 기반)';
  $('st-llm').className = 'pill' + (s.llm ? ' on' : ' warn');
  $('st-cells').textContent = `셀 ${s.cells} (학생 공개 ${s.visible})`;
  $('btn-auto').textContent = s.capturing ? '자동 수집 중지' : '자동 수집 시작';
  $('st-class').textContent = s.class ? `지금 수업: ${s.class.name}` : '수업 구분 없음';
  $('st-class').className = 'pill' + (s.class ? ' on' : '');
  showTimer(s);
  $('region').textContent = s.region ? `영역: ${s.region.join(', ')}` : '영역: 지정 안 됨 (화면 전체)';
  const st = s.stats;
  $('stats').textContent = `캡처 ${st.frames}장 · 처리 ${st.processed}회` + (st.last ? ` · 마지막 처리 ${st.last}` : '') + (st.error ? ` · 오류 ${st.error}` : '') + (s.capturing && st.paused ? ` · ${st.paused}` : '');
}

function statusTags(c) {
  const t = [];
  t.push(`<span class="tag ${c.status === '완성' ? 'done' : 'wait'}">${c.status}</span>`);
  if (c.kind === '확인용') t.push('<span class="tag check">확인용</span>');
  if (c.kind === '텍스트') t.push('<span class="tag check">텍스트 셀</span>');
  if (c.review) t.push(`<span class="tag review" title="${c.review}">검수 필요</span>`);
  if (c.fixed_by === 'llm') t.push('<span class="tag">LLM 교정</span>');
  if (c.fixed_by === 'manual') t.push('<span class="tag">직접 수정</span>');
  if (c.top_cut) t.push('<span class="tag">위 잘림</span>');
  if (c.version > 1) t.push(`<span class="tag">v${c.version}</span>`);
  return t.join(' ') + (c.review ? `<div class="muted">${c.review}</div>` : '');
}

// ── 편 목록 (10-14) — 편 = 셀의 날짜(완성 날짜, 대기 셀은 처음 본 날짜) — 수강생 웹 교보재 한 편과 같은 기준 ──
let PEN = (() => { try { return localStorage.getItem('admin-pen') || ''; } catch (e) { return ''; } })();   // '' = 전체
const dayOf = (c) => (c.completed_at || c.created_at || '').slice(0, 10);
let classNames = {};

function renderPens(cells) {
  const days = {};
  for (const c of cells) {
    const d = dayOf(c);
    days[d] = days[d] || { all: 0, done: 0 };
    days[d].all++; if (c.status === '완성') days[d].done++;
  }
  const list = Object.keys(days).sort().reverse();
  if (PEN && !days[PEN]) PEN = '';
  $('plist').innerHTML = `<div data-pen="" class="${PEN ? '' : 'on'}">전체 <span class="muted">(${cells.length})</span></div>` +
    list.map((d) => `<div data-pen="${d}" class="${d === PEN ? 'on' : ''}">${d || '날짜 없음'} <span class="muted">(${days[d].done}/${days[d].all})</span></div>`).join('');
  $('plist').querySelectorAll('[data-pen]').forEach((el) => (el.onclick = () => {
    PEN = el.dataset.pen;
    try { localStorage.setItem('admin-pen', PEN); } catch (e) { /* 저장 못 해도 그대로 동작 */ }
    refreshCells();
  }));
  $('ptitle').textContent = PEN ? `${PEN} 편 — 셀 ${days[PEN].all}개 (학생 공개 ${days[PEN].done})` : `전체 — 셀 ${cells.length}개`;
}

async function refreshCells() {
  const [all, classes] = await Promise.all([api('/api/cells'), api('/api/classes')]);
  classNames = Object.fromEntries(classes.map((k) => [k.id, k.name]));
  renderPens(all);
  const cells = PEN ? all.filter((c) => dayOf(c) === PEN) : all;
  const tb = $('cells');
  tb.innerHTML = '';
  let lastClass;
  for (const c of cells) {
    if (c.class_id !== lastClass) {                          // 수업 이름 구분 줄 ([새 수업 시작] 때 넣은 이름)
      lastClass = c.class_id;
      const hr = document.createElement('tr');
      hr.className = 'cls';
      hr.innerHTML = '<td colspan="4"></td>';
      hr.firstChild.textContent = '📘 ' + (classNames[c.class_id] || '수업 구분 전 셀');
      tb.appendChild(hr);
    }
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>#${c.id}<div class="muted">${c.exec_count ? '[' + c.exec_count + ']' : ''}</div></td>
      <td>${statusTags(c)}${c.frame ? `<div><a class="muted" href="/frames/${c.frame}" target="_blank">원본 화면</a></div>` : ''}</td>
      <td class="code"><input class="title"><textarea spellcheck="false"></textarea>
        ${c.output ? `<div class="muted">출력: ${c.output.slice(0, 80).replace(/</g, '&lt;')}</div>` : ''}</td>
      <td><button data-act="save">저장</button><br><br><button data-act="del">삭제</button></td>`;
    tr.querySelector('input').value = c.title || '';
    tr.querySelector('textarea').value = c.code || '';
    tr.querySelector('[data-act=save]').onclick = async () => {
      await api(`/api/cell/${c.id}`, { code: tr.querySelector('textarea').value, title: tr.querySelector('input').value, status: '완성' });
      log(`#${c.id} 저장`); refreshCells();
    };
    tr.querySelector('[data-act=del]').onclick = async () => {
      if (!confirm(`#${c.id} 셀을 삭제할까요?`)) return;
      await api(`/api/cell/${c.id}`, null, 'DELETE'); refreshCells();
    };
    tb.appendChild(tr);
  }
}

function showResult(r) {
  if (r.error) return log('오류: ' + r.error);
  const parts = (r.cells || []).map((c) => `#${c.id} ${c.action}(${c.status})`);
  log(r.kind === 'code' ? `코드 화면 → ${parts.join(', ') || '셀 없음'}` : '코드 화면이 아님 (건너뜀)');
}

// 영역 지정: 3초 뒤 화면을 찍고, 찍힌 화면 위에서 드래그 → 실제 화면 픽셀 좌표로 저장
let pick = null;
$('btn-region').onclick = async () => {
  $('picker').classList.add('on');
  $('pickbox').style.display = 'none';
  $('pickimg').removeAttribute('src');
  for (let n = 3; n > 0; n--) { $('pickmsg').textContent = `${n}초 뒤 화면을 찍습니다 — 지금 줌 화면으로 전환하세요`; await new Promise((r) => setTimeout(r, 1000)); }
  $('pickmsg').textContent = '찍는 중…';
  const s = await api('/api/screenshot', { delay: 0 });
  $('pickimg').src = '/screen.png?t=' + Date.now();
  $('pickmsg').textContent = `찍힌 화면(${s.width}×${s.height})에서 강사 코드가 보이는 영역을 드래그하세요. 참가자 이름·채팅은 빼 주세요.`;
  pick = null;
};
const wrap = $('pickwrap');
let dragFrom = null;
const rel = (e) => { const r = $('pickimg').getBoundingClientRect(); return [Math.max(0, Math.min(r.width, e.clientX - r.left)), Math.max(0, Math.min(r.height, e.clientY - r.top))]; };
wrap.addEventListener('mousedown', (e) => { if (!$('pickimg').src) return; dragFrom = rel(e); e.preventDefault(); });
window.addEventListener('mousemove', (e) => {
  if (!dragFrom) return;
  const [x, y] = rel(e), [x0, y0] = dragFrom, b = $('pickbox');
  Object.assign(b.style, { display: 'block', left: Math.min(x, x0) + 'px', top: Math.min(y, y0) + 'px', width: Math.abs(x - x0) + 'px', height: Math.abs(y - y0) + 'px' });
  const img = $('pickimg'), k = img.naturalWidth / img.getBoundingClientRect().width;
  pick = [Math.min(x, x0), Math.min(y, y0), Math.max(x, x0), Math.max(y, y0)].map((v) => Math.round(v * k));
});
window.addEventListener('mouseup', () => { dragFrom = null; });
$('pick-save').onclick = async () => {
  if (!pick || pick[2] - pick[0] < 50 || pick[3] - pick[1] < 50) { $('pickmsg').textContent = '먼저 화면 위에서 영역을 드래그하세요.'; return; }
  await api('/api/region', { region: pick }); log(`영역 저장: ${pick.join(', ')}`);
  $('picker').classList.remove('on'); refreshStatus();
};
$('pick-full').onclick = async () => { await api('/api/region', { region: null }); log('영역: 화면 전체'); $('picker').classList.remove('on'); refreshStatus(); };
$('pick-cancel').onclick = () => $('picker').classList.remove('on');
$('btn-auto').onclick = async () => { const s = await api('/api/status'); await api('/api/auto', { on: !s.capturing }); refreshStatus(); };
$('btn-now').onclick = async () => {
  log('캡처 중…'); const r = await api('/api/capture', {}); showResult(r);
  refreshCells(); refreshStatus();
};
$('btn-refix').onclick = async () => {
  const r = await api('/api/refix', {});
  log(r.llm ? `LLM 교정 대기열에 ${r.queued}개 추가 (분당 호출 한도에 맞춰 천천히 처리)` : 'LLM 키가 없습니다 — 키등록.bat으로 등록한 뒤 서버를 다시 켜세요');
};
$('cls-start').onclick = async () => {
  const name = $('cls-name').value.trim();
  if (!confirm(`'${name || '새 수업'}'을(를) 시작할까요? 이후 수집되는 셀은 새 수업으로 모입니다.`)) return;
  const r = await api('/api/class', { name });
  log(`새 수업 시작: ${r.name}`); $('cls-name').value = ''; refreshStatus(); refreshCells();
};
$('btn-reset').onclick = async () => { if (confirm('저장된 셀을 모두 지울까요?')) { await api('/api/reset', {}); refreshCells(); refreshStatus(); } };
$('file').onchange = async (e) => {
  for (const f of e.target.files) {
    const data = await new Promise((res) => { const fr = new FileReader(); fr.onload = () => res(fr.result); fr.readAsDataURL(f); });
    log(`${f.name} 처리 중…`);
    showResult(await api('/api/ingest', { image: data }));
  }
  e.target.value = '';
  refreshCells(); refreshStatus();
};

refreshStatus(); refreshCells();
setInterval(refreshStatus, 2000);
setInterval(() => { if (document.activeElement.tagName !== 'TEXTAREA' && document.activeElement.tagName !== 'INPUT') refreshCells(); }, 5000);

// ── 자동 중지 타이머 ─────────────────────────────────────────────────────
const hm = (sec) => `${Math.floor(sec / 3600)}시간 ${Math.floor(sec % 3600 / 60)}분`;
function showTimer(s) {
  const t = s.timer || {}, st = s.stats || {};
  const parts = [];
  if (s.capturing && st.started) parts.push(`수집 중 (시작 ${st.started})`);
  if (t.stop_at) parts.push(`자동 중지 ${t.stop_at} (${hm(t.stops_in_sec)} 남음)`);
  if (!s.capturing && st.stop_reason) parts.push(`마지막 중지 ${st.stopped}: ${st.stop_reason}`);
  $('tm-info').textContent = parts.length ? parts.join(' · ') : '타이머 없음';
}
$('tm-set').onclick = async () => {
  const m = Number($('tm-dur').value);
  if (!(m > 0)) { log('타이머: 분을 1 이상으로 넣어 주세요'); return; }
  await api('/api/timer', { duration_min: m });
  log(`타이머: 지금부터 ${m}분 수집 후 자동 중지`);
  refreshStatus();
};
$('tm-cancel').onclick = async () => { await api('/api/timer', { cancel: true }); log('타이머 끔 (수집은 계속)'); refreshStatus(); };
