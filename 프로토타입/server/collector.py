"""강의 화면(줌) 수집: 지정 영역을 0.5초마다 캡처 → 바뀐 뒤 몇 초간 그대로면 처리(타이핑 중인 코드는 저장 안 함).
타이머: 수집 시간(분)이 지나면 자동 중지 (녹화 강의 틀어 놓고 자리 비울 때).
수집 중에는 윈도우 절전·화면 꺼짐을 막는다 (잠금 화면은 못 막음 → 캡처가 검게 나옴)."""
import ctypes
import threading
import time
from datetime import datetime

import numpy as np
import config
import pipeline
from screen import grab                  # 화면 캡처 = mss (10-12, 예전 PIL ImageGrab)


OWN_PAGES = ('코드 따라잡기',)          # 운영 화면·수강생 웹 화면의 창 제목 (이 창이 맨 앞이면 수집하지 않음)


def own_window_in_front():
    """맨 앞 창이 이 시제품의 운영 화면·수강생 웹 화면인지 — 수집 중에 운영 화면을 보면 그 화면이 찍혀 셀로 섞이던 문제 방지"""
    try:
        u = ctypes.windll.user32
        h = u.GetForegroundWindow()
        buf = ctypes.create_unicode_buffer(512)
        u.GetWindowTextW(h, buf, 512)
        return any(t in buf.value for t in OWN_PAGES)
    except Exception:
        return False


def small(img):
    return np.asarray(img.convert('L').resize((160, 90)), dtype=np.float32)


ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x00000001, 0x00000002


def keep_awake(on):
    """윈도우 절전·화면 꺼짐 막기 (on=False면 원래대로). 호출한 스레드가 살아 있는 동안 유지된다."""
    try:
        flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED if on else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass                                                       # 윈도우가 아니면 무시


class Collector:
    def __init__(self):
        self.running = False
        self.stats = {'frames': 0, 'processed': 0, 'last': None, 'last_result': None, 'error': None,
                      'started': None, 'stopped': None, 'stop_reason': None}
        self._thread = None
        self.stop_at = None                                        # 자동 중지 시각 (epoch, 타이머 없으면 None)
        self.duration_min = None
        threading.Thread(target=self._watch, daemon=True).start()

    def start(self):
        if not self.running:
            self.running = True
            self.stats.update(started=time.strftime('%H:%M:%S'), stopped=None, stop_reason=None)
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def stop(self, reason='직접 중지'):
        if self.running:
            self.stats.update(stopped=time.strftime('%H:%M:%S'), stop_reason=reason)
        self.running = False
        self.stop_at = self.duration_min = None                   # 직접 멈추면 타이머도 끝

    # ── 자동 중지 타이머 ──────────────────────────────────────────────────────
    def set_timer(self, duration_min):
        """지금부터 duration_min분 뒤 자동 중지. 수집 중이 아니면 바로 시작한다."""
        if not self.running:
            self.start()
        self.duration_min = duration_min
        self.stop_at = time.time() + duration_min * 60
        return self.timer_info()

    def cancel_timer(self):
        """타이머만 끔 (수집은 계속)"""
        self.stop_at = self.duration_min = None
        return self.timer_info()

    def timer_info(self):
        return {'duration_min': self.duration_min,
                'stop_at': datetime.fromtimestamp(self.stop_at).strftime('%m-%d %H:%M') if self.stop_at else None,
                'stops_in_sec': int(self.stop_at - time.time()) if self.stop_at else None}

    def _watch(self):
        """1초마다: 타이머 시간이 되면 중지 + 수집 중에만 절전 방지 (서버가 켜져 있는 동안 계속 돈다)"""
        awake = False
        while True:
            try:
                if self.running and self.stop_at and time.time() >= self.stop_at:
                    self.stop(f'타이머 {self.duration_min:g}분 종료')
            except Exception as e:
                self.stats['error'] = f'타이머: {type(e).__name__}: {e}'
            if self.running != awake:
                keep_awake(self.running)
                awake = self.running
            time.sleep(1)

    def capture_now(self):
        """수동 캡처 — 안정 판정 없이 바로 처리 (발표 안전장치)"""
        img = grab(config.load()['region'])
        return self._process(img)

    def _process(self, img):
        r = pipeline.ingest(img)
        self.stats['processed'] += 1
        self.stats['last'] = time.strftime('%H:%M:%S')
        self.stats['last_result'] = r
        return r

    def _loop(self):
        prev, changed_at, done = None, time.time(), True
        while self.running:
            cfg = config.load()
            try:
                if own_window_in_front():                            # 운영 화면을 보는 동안은 건너뜀 (수집은 계속 켜져 있음)
                    self.stats['paused'] = '운영·수강생 화면이 맨 앞이라 잠시 건너뜀'
                    prev = None
                    time.sleep(cfg['interval_sec'])
                    continue
                self.stats['paused'] = None
                img = grab(cfg['region'])
                cur = small(img)
                self.stats['frames'] += 1
                if prev is None or np.abs(cur - prev).mean() > cfg['change_threshold']:
                    changed_at, done = time.time(), False            # 바뀜 → 안정될 때까지 기다림
                elif not done and time.time() - changed_at >= cfg['stable_sec']:
                    self._process(img)                               # 안정 → 처리
                    done = True
                prev = cur
                self.stats['error'] = None
            except Exception as e:
                self.stats['error'] = f'{type(e).__name__}: {e}'
            time.sleep(cfg['interval_sec'])
