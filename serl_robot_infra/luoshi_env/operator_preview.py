"""Optional raw-camera mirror; bounded shared RAM, no second SDK or disk stream."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import time
from urllib.parse import parse_qs, urlparse

import numpy as np


class PreviewSlot:
    """One overwrite-only RGB slot. A busy consumer never blocks acquisition."""
    def __init__(self, context, width, height):
        self.shape = (height, width, 3)
        self.pixels = context.RawArray('B', height * width * 3)
        self.received_ns = context.RawValue('q', 0)
        self.lock = context.Lock()
        self.last_published_ns = 0

    def publish(self, rgb, received_ns):
        if (rgb.shape != self.shape or rgb.dtype != np.uint8
                or received_ns - self.last_published_ns < 100_000_000):
            return False
        if not self.lock.acquire(False):
            return False
        try:
            np.copyto(np.frombuffer(self.pixels, np.uint8).reshape(self.shape), rgb)
            self.received_ns.value = received_ns
            self.last_published_ns = received_ns
        finally:
            self.lock.release()
        return True

    def read(self, now_ns=None):
        if not self.lock.acquire(False):
            return None
        try:
            stamp = self.received_ns.value
            age_ms = ((time.monotonic_ns() if now_ns is None else now_ns) - stamp) / 1e6
            if not stamp or age_ms < 0 or age_ms > 250:
                return None
            return np.frombuffer(self.pixels, np.uint8).reshape(self.shape).copy(), age_ms
        finally:
            self.lock.release()


def render(rgb, crop):
    import cv2
    raw = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    x1, y1, x2, y2 = crop or (0, 0, rgb.shape[1], rgb.shape[0])
    detail = raw[y1:y2, x1:x2].copy()
    height = raw.shape[0]
    zoom = cv2.resize(detail, (round(detail.shape[1] * height / detail.shape[0]), height),
                      interpolation=cv2.INTER_LINEAR)
    cv2.rectangle(raw, (x1, y1), (x2 - 1, y2 - 1), (0, 255, 0), 2)
    cv2.putText(raw, 'RAW', (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 0), 2)
    cv2.putText(zoom, 'ROI from RAW (same view)', (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 0), 1)
    return np.concatenate((raw, zoom), axis=1)


def display_crop(crop, shape, query):
    """Optional operator-only crop center; never changes model preprocessing."""
    height, width = shape[:2]
    default = crop or [0, 0, width, height]
    if 'cx' not in query or 'cy' not in query:
        return default
    try:
        cx, cy = int(query['cx'][0]), int(query['cy'][0])
    except (ValueError, IndexError):
        return default
    w, h = default[2] - default[0], default[3] - default[1]
    x, y = min(max(0, cx - w // 2), width - w), min(max(0, cy - h // 2), height - h)
    return [x, y, x + w, y + h]


PAGE = '''<!doctype html><meta charset="utf-8"><title>D405 操作辅助预览</title>
<style>body{background:#16191e;color:#eee;font:18px sans-serif;margin:20px}img{max-width:100%}
#status{color:#ffd274}#frame{visibility:hidden}</style>
<h2>D405 原图＋插口局部放大</h2><p>同一相机角度；此页面只预览，不录制、不发机器人指令。
键盘 s / p / t / y / f / 空格等操作请回到采集终端。</p>
<p>点击左侧原图移动放大框（仅显示；不改训练裁剪）。<button id="reset">恢复配置裁剪框</button></p>
<p id="status">等待图像…</p><img id="frame"><script>
const picture=document.getElementById('frame'),status=document.getElementById('status');
let lastOK=0, oldURL, center=null;
picture.onclick=e=>{const rect=picture.getBoundingClientRect();
const x=Math.round((e.clientX-rect.left)*picture.naturalWidth/rect.width);
const y=Math.round((e.clientY-rect.top)*picture.naturalHeight/rect.height);
if(x<__RAW_WIDTH__)center=[x,y];};
document.getElementById('reset').onclick=()=>{center=null;};
setInterval(()=>{if(performance.now()-lastOK>400){picture.style.visibility='hidden';status.textContent='画面未更新，请看现场；相机正在交接或暂未收到新帧。';}},100);
async function tick(){try{const query=center?'?cx='+center[0]+'&cy='+center[1]:'';
const r=await fetch('/frame.jpg'+query,{cache:'no-store',signal:AbortSignal.timeout(700)});
if(!r.ok)throw Error('stale');const blob=await r.blob();const url=URL.createObjectURL(blob);
picture.src=url;if(oldURL)URL.revokeObjectURL(oldURL);oldURL=url;lastOK=performance.now();
picture.style.visibility='visible';status.textContent='实时辅助画面（最多10 FPS）；源帧年龄 '+r.headers.get('X-Frame-Age-Ms')+' ms';
}catch(e){picture.style.visibility='hidden';status.textContent='暂无新鲜图像（相机交接或连接异常）；常驻预览会在采集结束后恢复。';}
setTimeout(tick,100);}tick();</script>'''


def serve(slot, crop, port, stop):
    """JPEG/browser work stays outside the camera and robot processes."""
    import cv2
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    cv2.setNumThreads(1)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.connection.settimeout(1)
            age = None
            if self.path == '/':
                body, kind, code = PAGE.replace('__RAW_WIDTH__', str(slot.shape[1])).encode(), 'text/html; charset=utf-8', 200
            elif self.path.split('?')[0] == '/frame.jpg':
                result = slot.read()
                if result is None:
                    body, kind, code = b'No fresh frame', 'text/plain', 503
                else:
                    rgb, age = result
                    selected = display_crop(crop, rgb.shape, parse_qs(urlparse(self.path).query))
                    ok, jpg = cv2.imencode('.jpg', render(rgb, selected), [cv2.IMWRITE_JPEG_QUALITY, 92])
                    body, kind, code = jpg.tobytes() if ok else b'', 'image/jpeg', 200 if ok else 503
            else:
                body, kind, code = b'Not found', 'text/plain', 404
            try:
                self.send_response(code)
                self.send_header('Content-Type', kind)
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(body)))
                if age is not None:
                    self.send_header('X-Frame-Age-Ms', str(round(age, 1)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass

    try:
        with ThreadingHTTPServer(('127.0.0.1', port), Handler) as server:
            server.timeout = .2
            while not stop.is_set():
                server.handle_request()
    except OSError as exc:
        print(f'辅助预览不可用（不影响采集）：{exc}', flush=True)
