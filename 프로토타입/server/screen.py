"""화면 캡처 — mss (10-12, 기획서 '화면 캡처 mss'에 맞춤. 예전 PIL ImageGrab과 같은 좌표·같은 그림 확인, 수집 영역 1장 33→17ms)"""
import threading

import mss
from PIL import Image

_local = threading.local()               # mss 캡처 객체는 스레드마다 따로 (여러 스레드가 같이 쓰면 안 됨)


def grab(region=None):
    """region = [x0, y0, x1, y1] (주 모니터 기준 픽셀 — 영역 지정과 같은 좌표), 없으면 주 모니터 전체"""
    sct = getattr(_local, 'sct', None)
    if sct is None:
        sct = _local.sct = mss.MSS()
    if region:
        x0, y0, x1, y1 = (int(v) for v in region)
        mon = {'left': x0, 'top': y0, 'width': x1 - x0, 'height': y1 - y0}
    else:
        mon = next((m for m in sct.monitors[1:] if m.get('is_primary') or (m['left'] == 0 and m['top'] == 0)), sct.monitors[1])
    s = sct.grab(mon)
    return Image.frombytes('RGB', s.size, s.bgra, 'raw', 'BGRX')
