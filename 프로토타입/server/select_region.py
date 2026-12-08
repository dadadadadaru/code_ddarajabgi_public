"""캡처 영역 지정: 화면 전체가 멈춘 그림으로 뜨면, 줌 안의 강사 코드 영역을 마우스로 끌어 지정한다 (Esc 취소)."""
import ctypes

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)             # 화면 배율(125% 등)과 무관하게 실제 픽셀 좌표 사용
except Exception:
    pass

import tkinter as tk

from PIL import ImageTk

import config
from screen import grab

shot = grab(None)                                              # 주 모니터 전체 (mss, 10-12)
root = tk.Tk()
root.attributes('-fullscreen', True)
root.attributes('-topmost', True)
sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
fx, fy = shot.width / sw, shot.height / sh
photo = ImageTk.PhotoImage(shot.resize((sw, sh)))
cv = tk.Canvas(root, width=sw, height=sh, highlightthickness=0, cursor='cross')
cv.pack()
cv.create_image(0, 0, image=photo, anchor='nw')
cv.create_text(sw // 2, 30, text='줌 화면에서 강사 코드가 보이는 영역을 드래그하세요 (Esc: 취소)',
               fill='yellow', font=('맑은 고딕', 18, 'bold'))
state = {'x': 0, 'y': 0, 'rect': None}


def down(e):
    state['x'], state['y'] = e.x, e.y
    state['rect'] = cv.create_rectangle(e.x, e.y, e.x, e.y, outline='red', width=3)


def move(e):
    if state['rect']:
        cv.coords(state['rect'], state['x'], state['y'], e.x, e.y)


def up(e):
    x0, x1 = sorted((state['x'], e.x))
    y0, y1 = sorted((state['y'], e.y))
    if x1 - x0 > 50 and y1 - y0 > 50:
        cfg = config.load()
        cfg['region'] = [int(x0 * fx), int(y0 * fy), int(x1 * fx), int(y1 * fy)]
        config.save(cfg)
        print('region', cfg['region'])
    root.destroy()


cv.bind('<ButtonPress-1>', down)
cv.bind('<B1-Motion>', move)
cv.bind('<ButtonRelease-1>', up)
root.bind('<Escape>', lambda e: root.destroy())
root.mainloop()
