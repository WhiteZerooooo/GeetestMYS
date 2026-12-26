"""Playwright 版极验滑块（V6 / type=multilink）求解器。

思路：不逆向 w 参数，直接让浏览器加载极验官方 JS，由它自己完成
设备指纹、w 生成与加密；我们只负责两件事：

1. 在页面里用 canvas 像素差找出缺口位置（极验 V6 的图是乱序切片，
   但浏览器已经把切片拼回 canvas，所以直接读 canvas 即可，无需 ddddocr）；
2. 用拟人轨迹拖动滑块。

关键点（踩过的坑）：
- 加载器必须是 gt.0.4.9.js（gt.0.js 是 404），且 api_server 必须为 apiv6.geetest.com；
- 米游社这个 gt 的 gettype.php 恒返回 fullpage，真正的验证类型由 ajax.php 决定，
  所以要先点「点击按钮进行验证」，等它自己加载 slide 库并渲染出滑块；
- 探测阶段报「网络不给力」时极验会换一个新的 challenge，那个 validate 对调用方无效，
  所以不做重试，直接失败让调用方重新取 challenge；
- 不要伪造 UA / window.chrome 等指纹：极验会因此改走旧版流程并在 verify 阶段报 error_03。
"""
import os
import random
import shutil
import tempfile
import time
from typing import Optional

_playwright_available = None
_sync_playwright = None

LOADER_JS = "https://static.geetest.com/static/js/gt.0.4.9.js"
CORE_JS = "https://static.geetest.com/static/js/geetest.6.0.9.js"
API_SERVER = "apiv6.geetest.com"

# 直接由本机浏览器请求极验接口，不经过外部中转。

# 指定浏览器可执行文件；留空则自动探测系统 Chrome
CHROME_PATH = ""

# 默认无头：不显示浏览器窗口，不需要桌面，关掉远程桌面也能跑。
# 代价是无头只能走 CDP 合成鼠标，极验行为风控会偶发 error_113（约三分之一概率通过），
# 所以调用方需要在失败时换一个新 challenge 重试（同一 challenge 不能重试）。
HEADLESS = True

# 诊断图片输出目录
DIAG_DIR = os.path.join(tempfile.gettempdir(), "geetest_diag")


def _find_chrome() -> Optional[str]:
    if CHROME_PATH and os.path.exists(CHROME_PATH):
        return CHROME_PATH
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
        "/usr/local/bin/google-chrome",
        "/opt/chrome/chrome-linux64/chrome",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                             r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\chrome.exe")
        path, _ = winreg.QueryValueEx(key, "")
        if path and os.path.exists(path):
            return path
    except Exception:
        pass
    return shutil.which("chrome") or shutil.which("chrome.exe") or shutil.which("google-chrome")


def is_playwright_available() -> bool:
    global _playwright_available, _sync_playwright
    if _playwright_available is not None:
        return _playwright_available
    try:
        from playwright.sync_api import sync_playwright
        _sync_playwright = sync_playwright
        _playwright_available = True
    except ImportError:
        _playwright_available = False
    return _playwright_available


def _build_page_html(gt: str, challenge: str) -> str:
    return """
<!DOCTYPE html><html><head><meta charset="utf-8"><title>GeetestSolver</title>
<script src="%s"></script>
<script src="%s"></script>
</head><body>
<div id="captcha"></div>
<script>
window.__ready = false;
window.__result = null;
window.__error = null;
window.__initCount = 0;
// 极验组件初始化入口；需要重开流程时可再次调用（会清空容器并重置状态）
window.__doInit = function () {
  window.__ready = false;
  window.__result = null;
  window.__error = null;
  var box = document.getElementById('captcha');
  if (box) box.innerHTML = '';
  var my = ++window.__initCount;
  initGeetest({
    gt: "%s", challenge: "%s", offline: false, new_captcha: true,
    product: "embed", width: "100%%", lang: "zh-cn", https: true,
    protocol: "https://", api_server: "%s"
  }, function (obj) {
    // 旧实例的回调不能再改新实例的状态
    if (my !== window.__initCount) return;
    window.__obj = obj;
    obj.appendTo("#captcha");
    obj.onReady(function () { if (my === window.__initCount) window.__ready = true; });
    obj.onSuccess(function () { if (my === window.__initCount) window.__result = obj.getValidate(); });
    obj.onError(function (e) { if (my === window.__initCount) window.__error = e; });
  });
};
window.__doInit();
</script></body></html>
""" % (CORE_JS, LOADER_JS, gt, challenge, API_SERVER)


# 在页面里计算缺口：canvas_bg 有洞，canvas_fullbg 完整，两图相减即缺口区域
_DETECT_JS = r"""
() => {
  const bg = document.querySelector('canvas.geetest_canvas_bg');
  const full = document.querySelector('canvas.geetest_canvas_fullbg');
  if (!bg || !full) return { error: 'canvas_not_found' };
  const w = bg.width, h = bg.height;
  if (!w || !h) return { error: 'canvas_empty' };
  const a = bg.getContext('2d').getImageData(0, 0, w, h).data;
  const b = full.getContext('2d').getImageData(0, 0, w, h).data;
  let fullNonZero = 0;
  for (let i = 3; i < b.length; i += 4) if (b[i] > 0) fullNonZero++;
  let bgNonZero = 0;
  for (let i = 3; i < a.length; i += 4) if (a[i] > 0) bgNonZero++;
  const colCount = new Array(w).fill(0);
  const holeMask = new Uint8Array(w * h);
  let minX = w, maxX = -1, minY = h, maxY = -1, count = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      const d = Math.abs(a[i] - b[i]) + Math.abs(a[i + 1] - b[i + 1]) + Math.abs(a[i + 2] - b[i + 2]);
      if (d > 70) {
        holeMask[y * w + x] = 1;
        colCount[x]++; count++;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  let left = -1;
  for (let x = 0; x < w; x++) {
    if (colCount[x] > h * 0.12) { left = x; break; }
  }
  // 拼图块在 slice 画布里的真实像素（用作形状模板）。
  // 注意用 alpha>200 的严格阈值：画布外围有一圈半透明阴影，用低阈值会把轮廓撑大 5~6px。
  const sl = document.querySelector('canvas.geetest_canvas_slice');
  let pieceLeft = -1, pieceW = 0, pieceTop = -1, pieceH = 0;
  let pmask = null;
  if (sl && sl.width && sl.height && sl.width === w && sl.height === h) {
    const sw = sl.width, sh = sl.height;
    const sd = sl.getContext('2d').getImageData(0, 0, sw, sh).data;
    let mnx = sw, mxx = -1, mny = sh, mxy = -1;
    for (let y = 0; y < sh; y++) {
      for (let x = 0; x < sw; x++) {
        if (sd[(y * sw + x) * 4 + 3] > 200) {
          if (x < mnx) mnx = x;
          if (x > mxx) mxx = x;
          if (y < mny) mny = y;
          if (y > mxy) mxy = y;
        }
      }
    }
    if (mxx >= 0) {
      pieceLeft = mnx; pieceTop = mny;
      pieceW = mxx - mnx + 1; pieceH = mxy - mny + 1;
      pmask = new Uint8Array(pieceW * pieceH);
      for (let y = 0; y < pieceH; y++) {
        for (let x = 0; x < pieceW; x++) {
          const si = ((mny + y) * sw + (mnx + x)) * 4;
          pmask[y * pieceW + x] = sd[si + 3] > 200 ? 1 : 0;
        }
      }
    }
  }

  // 形状重合度匹配：拼图块就是缺口处切下来的，两者轮廓完全一致，
  // 所以把块掩码平移后与缺口掩码重合度最高的偏移，就是需要拖动的距离。
  // 不能用像素内容做 SAD——块带高亮描边，内容匹配会跑到偏小的错误位置。
  let matchX = -1, matchScore = 0;
  if (pmask) {
    const px = [], py = [];
    for (let y = 0; y < pieceH; y++) {
      for (let x = 0; x < pieceW; x++) {
        if (pmask[y * pieceW + x]) { px.push(pieceLeft + x); py.push(pieceTop + y); }
      }
    }
    const pArea = px.length;
    const base = minX - pieceLeft;
    for (let dy = -4; dy <= 4; dy++) {
      for (let dx = base - 10; dx <= base + 10; dx++) {
        let hit = 0;
        for (let k = 0; k < pArea; k++) {
          const xx = px[k] + dx, yy = py[k] + dy;
          if (xx < 0 || xx >= w || yy < 0 || yy >= h) continue;
          if (holeMask[yy * w + xx]) hit++;
        }
        const score = hit / pArea;
        if (score > matchScore ||
            (score === matchScore && Math.abs(dx - base) < Math.abs(matchX - base))) {
          matchScore = score; matchX = dx;
        }
      }
    }
  }

  const rect = bg.getBoundingClientRect();
  return {
    w, h, count, minX, maxX, minY, maxY, left, fullNonZero, bgNonZero,
    cssW: rect.width, cssH: rect.height,
    scale: rect.width / w,
    pieceLeft, pieceW, pieceTop, pieceH, matchX,
    matchScore: Math.round(matchScore * 1000) / 1000
  };
}
"""


def _human_track(distance: float) -> list:
    """拟人轨迹：缓入-快-缓出 + 随机游走抖动 + 过冲回正 + 落点停顿。

    极验 V6 的行为分析会统计 mousemove 事件序列：事件密度、每步位移、
    时间间隔、加速度曲线，以及 y 轴抖动是否规律。人手抖是随机的，
    用固定正弦波会呈现周期性，反而更像脚本，所以这里 y 全部走随机游走。
    """
    total = max(float(distance), 1.0)
    target = total + random.uniform(1.0, 3.0)      # 略微过冲，稍后回正
    track = []
    cur = 0.0
    y = 0.0
    t = 0.0
    guard = 0
    while cur < target and guard < 1600:
        guard += 1
        progress = cur / target
        # 速度曲线：起步加速、中段最快、临近减速。整体偏慢，贴近真人拖动节奏
        # （太快、事件太密会被行为分析判为脚本，手动能过就是节奏更自然）。
        if progress < 0.2:
            base_speed = 0.6 + progress / 0.2 * 1.6          # 0.6 -> 2.2
        elif progress < 0.7:
            base_speed = 2.2 + (progress - 0.2) / 0.5 * 1.6  # 2.2 -> 3.8
        else:
            base_speed = 3.8 - (progress - 0.7) / 0.3 * 3.0  # 3.8 -> 0.8
        step = max(0.4, base_speed * random.uniform(0.5, 1.4))
        if cur > 6 and random.random() < 0.06:
            step = -random.uniform(0.4, 1.4)                  # 手抖回拉
        cur = max(0.0, min(cur + step, target))
        # y 轴随机游走 + 偶发大幅抖动
        y += random.uniform(-0.7, 0.7)
        if random.random() < 0.05:
            y += random.uniform(-2.0, 2.0)
        y = max(-4.0, min(4.0, y))
        # 事件间隔：整体偏慢；首尾更慢；偶发明显停顿（真人拖动会中途停一下）
        dt = random.uniform(0.012, 0.024)
        if progress < 0.2 or progress > 0.8:
            dt *= random.uniform(1.3, 2.0)
        if random.random() < 0.07:
            dt += random.uniform(0.04, 0.12)
        t += dt
        track.append([cur, y, t])
    # 过冲回正：从过冲位置退回真实距离
    back = cur - total
    if back > 0.2:
        n = max(int(back) + 2, 4)
        start_x = cur
        for i in range(1, n + 1):
            y += random.uniform(-0.5, 0.5)
            t += random.uniform(0.012, 0.026)
            track.append([start_x - back * i / n, y, t])
    # 落点后轻微停顿抖动（x 固定在目标位，只抖 y）
    final_x = track[-1][0] if track else total
    for _ in range(random.randint(1, 3)):
        y += random.uniform(-0.6, 0.6)
        t += random.uniform(0.015, 0.04)
        track.append([final_x, y, t])
    return track


def _approach(page, tx: float, ty: float):
    """把光标分多步移到滑块上。一次瞬移不像真人，极验的行为分析会记账。"""
    start_x = max(2.0, min(1276.0, tx + random.uniform(-180, 180)))
    start_y = max(2.0, min(896.0, ty + random.uniform(-120, 120)))
    page.mouse.move(start_x, start_y)
    steps = random.randint(8, 16)
    for i in range(1, steps + 1):
        p = i / steps
        e = 1 - (1 - p) ** 2          # 先快后慢
        page.mouse.move(start_x + (tx - start_x) * e + random.uniform(-1.5, 1.5),
                        start_y + (ty - start_y) * e + random.uniform(-1.5, 1.5),
                        steps=1)
        time.sleep(random.uniform(0.008, 0.025))
    page.mouse.move(tx, ty, steps=1)


def _cdp_drag(page, sx: float, sy: float, distance: float, log):
    """用 CDP 注入鼠标事件拖动（非 Windows 或系统级鼠标不可用时的回退方案）。"""
    _approach(page, sx, sy)
    for _ in range(random.randint(6, 10)):
        page.mouse.move(sx + random.uniform(-1.5, 1.5),
                        sy + random.uniform(-1.5, 1.5), steps=1)
        time.sleep(random.uniform(0.18, 0.4))
    page.mouse.move(sx, sy)
    time.sleep(random.uniform(0.1, 0.2))
    page.mouse.down()
    time.sleep(random.uniform(0.08, 0.16))

    track = _human_track(distance)
    log(f"CDP 拖拽轨迹: {len(track)} 个事件, 时长 {track[-1][2]:.2f}s, 距离 {distance}")
    last_t = 0.0
    for x, dy, t in track:
        page.mouse.move(sx + x, sy + dy, steps=1)
        dt = t - last_t
        last_t = t
        if dt > 0:
            time.sleep(dt)
    time.sleep(random.uniform(0.08, 0.18))
    page.mouse.up()


def _os_drag(page, sx: float, sy: float, distance: float, log) -> bool:
    """用 Windows 系统级鼠标事件拖动滑块，让浏览器收到与物理鼠标一致的输入。

    CDP 的 Input.dispatchMouseEvent 合成的 mousemove 缺少真实硬件的底层特征，
    极验 V6 的行为分析会在 verify 阶段直接返回 error_113 forbidden。手动拖拽
    （真实硬件事件）能过、脚本过不去，差别就在这里，所以这里改走系统级注入。
    仅 Windows 可用；其它平台或注入失败时返回 False，由调用方回退 CDP。
    """
    if os.name != "nt":
        return False
    try:
        import ctypes
        user32 = ctypes.windll.user32
        user32.SetProcessDPIAware()
    except Exception as e:
        log(f"系统级鼠标不可用，回退 CDP: {e}")
        return False

    sw = user32.GetSystemMetrics(0) or 1280
    sh = user32.GetSystemMetrics(1) or 900
    MOUSEEVENTF_MOVE = 0x0001
    MOUSEEVENTF_LEFTDOWN = 0x0002
    MOUSEEVENTF_LEFTUP = 0x0004
    MOUSEEVENTF_ABSOLUTE = 0x8000

    def move_to(x, y):
        # 走输入队列注入移动（mouse_event），比 SetCursorPos 更接近真实硬件，
        # 会同时产生 WM_MOUSEMOVE 与原始指针事件，浏览器无法与物理鼠标区分。
        nx = int(round(x * 65535 / max(sw - 1, 1)))
        ny = int(round(y * 65535 / max(sh - 1, 1)))
        user32.mouse_event(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE, nx, ny, 0, 0)

    # 尽量把 Chrome 窗口置前并聚焦，否则系统级鼠标注入会落到别的窗口上。
    try:
        page.bring_to_front()
    except Exception:
        pass
    # 可靠置前：Chrome 抢前台常被 Windows 前台锁拦下，用「按一下 ALT 解锁 + SetForegroundWindow」，
    # 再校验 GetForegroundWindow。远程触发时窗口抢不到前台，是 server 里失败最常见的原因。
    fg_ok = False
    try:
        hwnd = user32.FindWindowW(0, ctypes.c_wchar_p("GeetestSolver"))
        if hwnd:
            user32.ShowWindow(hwnd, 9)          # SW_RESTORE
            VK_MENU = 0x12
            user32.keybd_event(VK_MENU, 0, 0, 0)
            user32.SetForegroundWindow(hwnd)
            user32.keybd_event(VK_MENU, 0, 2, 0)  # 释放 ALT
            time.sleep(0.15)
            fg_ok = (user32.GetForegroundWindow() == hwnd)
    except Exception:
        pass
    log(f"Chrome 置前: {'成功' if fg_ok else '失败(系统级鼠标可能落不到窗口上)'}")
    time.sleep(0.35)

    # 记录页面实际收到的 mousemove 坐标，用于校准视口原点与自检落点。
    try:
        page.evaluate("""() => {
            window.__lm = null;
            if (!window.__lmHooked) {
                window.__lmHooked = true;
                window.addEventListener('mousemove',
                    e => { window.__lm = [e.clientX, e.clientY, e.screenX, e.screenY]; }, true);
            }
        }""")
        geo = page.evaluate("""() => ({sx: screenX, sy: screenY,
            ow: outerWidth, oh: outerHeight, iw: innerWidth, ih: innerHeight,
            dpr: devicePixelRatio || 1})""")
        dpr = geo["dpr"] or 1
        bd = (geo["ow"] - geo["iw"]) / 2.0
        ox0 = geo["sx"] + bd                              # 视口原点 X（CSS px，估算）
        oy0 = geo["sy"] + (geo["oh"] - geo["ih"]) - bd    # 视口原点 Y（CSS px，估算）
        # 先把光标移到窗口正中（一定在页面内），读回实测 screenX-clientX 得到原点
        cxp = int((ox0 + geo["iw"] / 2.0) * dpr)
        cyp = int((oy0 + geo["ih"] / 2.0) * dpr)
        move_to(cxp, cyp)
        time.sleep(0.06)
        move_to(cxp + 2, cyp + 2)
        time.sleep(0.12)
        m = page.evaluate("window.__lm")
    except Exception as e:
        log(f"坐标校准失败，回退 CDP: {e}")
        return False
    if m:
        ox = m[2] - m[0]   # 视口原点 X（CSS px），实测最准
        oy = m[3] - m[1]   # 视口原点 Y（CSS px）
    else:
        ox, oy = ox0, oy0  # 没收到 mousemove（窗口未置顶）时退回几何估算
        log(f"未收到 mousemove，使用几何估算原点=({ox:.0f},{oy:.0f})")

    def to_phys(px, py):
        return int(round((ox + px) * dpr)), int(round((oy + py) * dpr))

    # 落点自检：把光标移到滑块中心，读回页面实际收到的 client 坐标，
    # 确认光标真的落在按钮上；偏差过大就用实测值修正原点再移一次。
    # 这样「没拖到」不再是黑盒——日志会直接显示落点偏差。
    bx, by = to_phys(sx, sy)
    page.evaluate("window.__lm = null")
    move_to(bx, by)
    time.sleep(0.05)
    move_to(bx + 1, by + 1)
    time.sleep(0.1)
    lm = page.evaluate("window.__lm")
    if lm:
        ex = lm[0] - sx
        ey = lm[1] - sy
        if abs(ex) > 6 or abs(ey) > 6:
            ox = ox - ex           # 实测偏差修正原点
            oy = oy - ey
            bx, by = to_phys(sx, sy)
            move_to(bx, by)
            time.sleep(0.06)
            log(f"落点偏差=({ex:.1f},{ey:.1f})，修正原点=({ox:.0f},{oy:.0f}) "
                f"按钮屏幕坐标=({bx},{by})")
        else:
            log(f"落点自检通过：光标已在按钮上（偏差 {ex:.1f},{ey:.1f}px）")
    else:
        log("落点自检未收到 mousemove，无法确认落点（窗口可能未聚焦）")
    log(f"OS 拖动: 视口原点=({ox:.0f},{oy:.0f}) dpr={dpr} 按钮屏幕坐标=({bx},{by})")

    # 先在图片区域扫两眼（真人会先看缺口在哪），再移向滑块
    for _ in range(random.randint(1, 3)):
        wx = bx + random.randint(-110, 110)
        wy = max(4, by - random.randint(70, 170))   # 缺口在滑块上方
        move_to(wx, wy)
        time.sleep(random.uniform(0.2, 0.55))
    # 从附近位置移向滑块，像真人一样接近
    ax = bx + random.randint(-160, 160)
    ay = by + random.randint(-110, 110)
    move_to(ax, ay)
    time.sleep(random.uniform(0.06, 0.15))
    steps = random.randint(10, 18)
    for i in range(1, steps + 1):
        p = i / steps
        e = 1 - (1 - p) ** 2
        move_to(int(round(ax + (bx - ax) * e + random.uniform(-1.5, 1.5))),
                int(round(ay + (by - ay) * e + random.uniform(-1.5, 1.5))))
        time.sleep(random.uniform(0.012, 0.028))
    move_to(bx, by)
    # 停在滑块上「看一眼」，停留期间光标轻微抖动，模拟真人反应时间
    for _ in range(random.randint(6, 10)):
        move_to(bx + random.randint(-2, 2), by + random.randint(-2, 2))
        time.sleep(random.uniform(0.15, 0.38))
    move_to(bx, by)
    time.sleep(random.uniform(0.08, 0.18))

    user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
    time.sleep(random.uniform(0.08, 0.16))

    track = _human_track(distance)
    log(f"OS 拖拽轨迹: {len(track)} 个事件, 时长 {track[-1][2]:.2f}s, 距离 {distance}")
    last_t = 0.0
    for x, dy, t in track:
        # x/dy 是 CSS px，换算成物理像素再叠加到按钮的物理坐标上
        move_to(bx + int(round(x * dpr)), by + int(round(dy * dpr)))
        dt = t - last_t
        last_t = t
        if dt > 0:
            time.sleep(dt)
    time.sleep(random.uniform(0.08, 0.18))
    user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
    return True


def _new_result() -> dict:
    return {
        "success": False,
        "validate": "",
        "seccode": "",
        "challenge": "",
        "error": "",
        "stage": "init",
        "distance": 0,
    }


def solve_slide_with_playwright(
    gt: str,
    challenge: str,
    headless: Optional[bool] = None,
    timeout: int = 30000,
) -> dict:
    """求解滑块。

    challenge 与 validate 是绑定的，极验内部换 challenge 后拿到的 validate 调用方用不了，
    所以失败就直接返回，由调用方重新取 challenge。
    """
    return _solve_once(gt, challenge, headless, timeout)


def _solve_once(
    gt: str,
    challenge: str,
    headless: Optional[bool] = None,
    timeout: int = 30000,
) -> dict:
    """用浏览器求解极验滑块。

    headless 为 None 时用模块常量 HEADLESS（服务器上由 xvfb 提供虚拟屏走有头模式）。

    Returns:
        {success, validate, seccode, challenge, error, stage, distance}
        validate/seccode/challenge 取自 getValidate()，其中 challenge 可能已被
        极验追加后缀，调用方应使用返回的 challenge 提交。
    """
    if headless is None:
        headless = HEADLESS
    result = _new_result()
    if not is_playwright_available():
        result["error"] = "Playwright 不可用，请安装: pip install playwright"
        return result

    t0 = time.time()

    def log(msg):
        print(f"[playwright_slide +{time.time() - t0:.1f}s] {msg}")

    try:
        with _sync_playwright() as p:
            # 只留必要参数。--disable-background-networking / --js-flags 这类开关会让浏览器
            # 行为和真实 Chrome 不一致，极验会据此走另一套（旧版）流程并直接报 error_03。
            args = [
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--disable-blink-features=AutomationControlled",
            ]
            # 注意：不要加 --disable-gpu / --disable-software-rasterizer。
            # 这两个参数会让 WebGL 直接不可用，而极验会探测 WebGL/Canvas 指纹，
            # 没有 WebGL 的浏览器很容易被判定为机器，verify 直接返回 forbidden。
            # 也不要加 --single-process，实测在 Linux 容器里会导致 CDP 连接失败。
            if headless:
                # 旧版 --headless 会把 UA 写成 "HeadlessChrome/..."，任何真实用户都不会有
                # 这个词，极验一眼判定为机器人（verify 阶段 error_113 forbidden）。
                # 改用新版无头模式：UA 是正常的 Chrome/...，sec-ch-ua 等客户端指纹自动一致，
                # 无需伪造；同样不需要桌面，关掉远程桌面照样跑。
                launch_kwargs = {"headless": False, "args": args + ["--headless=new"]}
            else:
                launch_kwargs = {"headless": False, "args": args}
            # 去掉 Playwright 默认注入的 --enable-automation：这是最直白的自动化标记。
            # 去掉后浏览器启动参数与「手动双击打开」几乎一致，减少被极验判定的依据。
            launch_kwargs["ignore_default_args"] = ["--enable-automation"]
            chrome = _find_chrome()
            if chrome:
                launch_kwargs["executable_path"] = chrome
            browser = p.chromium.launch(**launch_kwargs)
            try:
                # 无头模式（含 --headless=new）UA 一定带 "HeadlessChrome"，这是明确的
                # 机器人特征。这里在 headless 时把 UA 还原成同主版本的正常 Chrome UA，
                # 与真实有头 Chrome 逐字节一致，避免极验据此判定自动化。
                ctx_kwargs = {"viewport": {"width": 1280, "height": 900}, "locale": "zh-CN"}
                if headless:
                    major = (browser.version or "158.0.0.0").split(".")[0]
                    ctx_kwargs["user_agent"] = (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        f"Chrome/{major}.0.0.0 Safari/537.36"
                    )
                ctx = browser.new_context(**ctx_kwargs)
                page = ctx.new_page()

                # 抓包：极验的 verify 请求到底带了什么 Referer/Cookie，返回体又是什么，
                # 是定位 error_113（服务端 forbidden）唯一靠谱的依据
                def _on_request(req):
                    if "geetest.com" in req.url and ("ajax.php" in req.url or "get.php" in req.url):
                        h = req.headers
                        body = ""
                        try:
                            body = req.post_data or ""
                        except Exception:
                            pass
                        log(f"REQ {req.url[:90]} referer={h.get('referer')} "
                            f"origin={h.get('origin')} cookie={h.get('cookie')}")
                        if body:
                            log(f"  POST({len(body)}): {body[:120]}")
                        else:
                            from urllib.parse import urlparse, parse_qs
                            q = parse_qs(urlparse(req.url).query)
                            wv = q.get('w', [''])[0]
                            log(f"  GET url长度={len(req.url)} w长度={len(wv)}")
                            if len(wv) > 500:
                                try:
                                    os.makedirs(DIAG_DIR, exist_ok=True)
                                    with open(os.path.join(DIAG_DIR, "verify_url.txt"), "w",
                                              encoding="utf-8") as f:
                                        f.write(req.url)
                                    log(f"  w 原文已保存到 {DIAG_DIR}/verify_url.txt")
                                except Exception as e:
                                    log(f"  w 保存失败: {e}")

                def _on_response(resp):
                    if "geetest.com" in resp.url and ("ajax.php" in resp.url or "get.php" in resp.url):
                        try:
                            body = resp.text()[:600]
                        except Exception:
                            body = "<unreadable>"
                        log(f"RESP {resp.status} {resp.url[:70]} -> {body}")

                page.on("request", _on_request)
                page.on("response", _on_response)
                # 老版 geetest.6.0.9.js 在新版 Chrome 上可能初始化报错，
                # 报错后 w 就是废的（表现为 error_03 param decrypt error）
                page.on("pageerror", lambda e: log(f"JS错误: {e}"))

                log("极验接口使用浏览器直连，不经过中转")

                result["stage"] = "load_page"
                html = _build_page_html(gt, challenge)
                # 必须用真实 http 源承载页面：about:blank 是不透明源，
                # document.cookie / localStorage 会抛异常，极验提交时才去读
                # get.php 阶段存下的加密 key，读不到就会用错 key 加密，
                # 表现为「探测 ajax.php 正常、提交 ajax.php 却 error_03」
                page.route("http://geetest.local/**",
                           lambda route: route.fulfill(
                               status=200,
                               content_type="text/html; charset=utf-8",
                               body=html))
                page.goto("http://geetest.local/", wait_until="domcontentloaded", timeout=timeout)

                # 记录浏览器指纹。极验会根据客户端特征决定走新版还是旧版流程，
                # 旧版流程必然 error_03，所以这里把屏幕/窗口尺寸也打出来，
                # 便于对比「服务进程里跑的 Chrome」和「RDP 桌面里手动跑的 Chrome」。
                try:
                    env = page.evaluate("""() => {
                        const c = document.createElement('canvas');
                        const gl = c.getContext('webgl') || c.getContext('experimental-webgl');
                        let ren = '';
                        if (gl) {
                            const d = gl.getExtension('WEBGL_debug_renderer_info');
                            if (d) ren = gl.getParameter(d.UNMASKED_RENDERER_WEBGL);
                        }
                        const uaData = navigator.userAgentData;
                        return {ua: navigator.userAgent, platform: navigator.platform,
                                webgl: !!gl, renderer: ren, cores: navigator.hardwareConcurrency,
                                screen: [screen.width, screen.height],
                                outer: [outerWidth, outerHeight],
                                inner: [innerWidth, innerHeight],
                                dpr: devicePixelRatio,
                                brands: uaData ? uaData.brands.map(b => b.brand + '/' + b.version) : null,
                                mobile: uaData ? uaData.mobile : null};
                    }""")
                    log(f"环境指纹: {env}")
                except Exception as e:
                    log(f"环境指纹获取失败: {e}")

                return _run_attempt(page, log, headless)
            finally:
                try:
                    browser.close()
                except Exception:
                    pass
    except Exception as e:
        import traceback
        traceback.print_exc()
        result["stage"] = "exception"
        result["error"] = str(e)
        return result


def _run_attempt(page, log, headless: bool = False) -> dict:
    """在页面里跑一次完整求解。"""
    result = _new_result()

    # 等组件就绪（get.php 回来并 appendTo 完成）
    result["stage"] = "wait_ready"
    ready = False
    deadline = time.time() + 20
    while time.time() < deadline:
        try:
            st = page.evaluate("() => ({ready: !!window.__ready, err: window.__error})")
        except Exception as e:
            log(f"读取组件状态失败: {e}")
            st = {}
        if st.get("ready"):
            ready = True
            break
        if st.get("err"):
            result["stage"] = "captcha_error"
            result["error"] = str(st["err"])
            break
        time.sleep(0.3)
    if not ready:
        if not result["error"]:
            result["stage"] = "not_ready"
            result["error"] = "验证码组件未就绪"
        return result

    result["stage"] = "click_radar"
    # 这个 gt 的 gettype 恒为 fullpage，需点一下按钮才会加载真正的类型库
    btn = page.locator(".geetest_radar_btn")
    if btn.count() > 0:
        try:
            btn.first.click(timeout=5000)
        except Exception as e:
            log(f"点击按钮失败: {e}")

    result["stage"] = "wait_slider"
    # 探测阶段若报「网络不给力」，SDK 会换一个新的 challenge，那个 validate 对调用方
    # 无效，所以这里不重试，直接失败，让调用方重新取一个 challenge 再来。
    try:
        page.wait_for_selector(".geetest_slider_button", state="visible", timeout=15000)
    except Exception:
        try:
            txt = page.evaluate("() => (document.body.innerText || '').slice(0, 80)")
        except Exception:
            txt = ""
        result["stage"] = "no_slider"
        result["error"] = f"未出现滑块（探测阶段失败）: {txt!r}"
        return result

    # 等 canvas 画完：低配实例（0.1 vCPU）渲染很慢，
    # 只判断「有像素」会在图只画了一半时就误检缺口（表现为 distance 偏小、
    # 验证返回「请正确拼合图像」）。要求画满一半以上且缺口位置连续两次一致。
    deadline = time.time() + 30
    info = None
    prev_left = None
    stable = 0
    while time.time() < deadline:
        info = page.evaluate(_DETECT_JS)
        if info and not info.get("error"):
            w, h = info.get("w", 0), info.get("h", 0)
            area = w * h
            painted = (info.get("fullNonZero", 0) >= area * 0.5
                       and info.get("bgNonZero", 0) >= area * 0.4)
            if painted and info.get("count", 0) > 0 and info.get("left", -1) >= 0:
                # 以模板匹配结果作为稳定判据（没有匹配结果时退回 left）
                key = info.get("matchX", -1)
                if key <= 0:
                    key = info.get("left")
                if key == prev_left:
                    stable += 1
                    if stable >= 2:
                        break
                else:
                    prev_left = key
                    stable = 0
        time.sleep(0.4)
    log(f"缺口检测: {info}")
    # 诊断：记录关键元素位置，并把两张 canvas 导出，便于核对缺口与拼图块的实际关系
    try:
        diag = page.evaluate("""() => {
            const q = s => { const e = document.querySelector(s); if (!e) return null;
                const r = e.getBoundingClientRect();
                return {x: Math.round(r.x), y: Math.round(r.y),
                        w: Math.round(r.width), h: Math.round(r.height)}; };
            return {track: q('.geetest_slider'), button: q('.geetest_slider_button'),
                    slice: q('.geetest_canvas_slice'), bg: q('canvas.geetest_canvas_bg')};
        }""")
        log(f"元素尺寸: {diag}")
    except Exception as e:
        log(f"元素尺寸获取失败: {e}")
    if DIAG_DIR:
        try:
            import base64
            os.makedirs(DIAG_DIR, exist_ok=True)
            for name, sel in (("bg", "canvas.geetest_canvas_bg"),
                              ("full", "canvas.geetest_canvas_fullbg"),
                              ("slice", "canvas.geetest_canvas_slice")):
                data_url = page.evaluate(
                    "s => { const e = document.querySelector(s);"
                    " return e ? e.toDataURL('image/png') : null; }", sel)
                if data_url and "," in data_url:
                    with open(os.path.join(DIAG_DIR, f"geetest_{name}.png"), "wb") as f:
                        f.write(base64.b64decode(data_url.split(",", 1)[1]))
            log(f"canvas 已导出到 {DIAG_DIR}")
        except Exception as e:
            log(f"canvas 导出失败: {e}")
    if not info or info.get("error"):
        result["stage"] = "detect_failed"
        result["error"] = f"缺口检测失败: {info}"
        return result
    if info.get("left", -1) < 0:
        result["stage"] = "detect_failed"
        result["error"] = f"未找到缺口: {info}"
        return result

    distance = round(info["left"] * info["scale"], 1)
    match_x = info.get("matchX", -1)
    if match_x > 0:
        distance = round(match_x * info["scale"], 1)
    elif info.get("pieceLeft", -1) >= 0 and info.get("minX", -1) > 0:
        distance = round((info["minX"] - info["pieceLeft"]) * info["scale"], 1)
    elif info.get("minX", -1) > 0:
        distance = round(info["minX"] * info["scale"], 1)
    result["distance"] = distance
    # 失败时随响应返回检测详情，便于定位是「缺口坐标错」还是「行为被判机器」
    result["detect"] = {
        "w": info.get("w"), "h": info.get("h"), "left": info.get("left"),
        "scale": round(info.get("scale", 1), 4),
        "count": info.get("count"), "fullNonZero": info.get("fullNonZero"),
        "bgNonZero": info.get("bgNonZero"),
        "pieceLeft": info.get("pieceLeft"), "pieceW": info.get("pieceW"),
        "pieceTop": info.get("pieceTop"), "pieceH": info.get("pieceH"),
        "minX": info.get("minX"), "maxX": info.get("maxX"),
        "matchX": match_x, "matchScore": info.get("matchScore"),
    }
    result["stage"] = "drag"

    box = page.locator(".geetest_slider_button").first.bounding_box()
    if not box:
        result["stage"] = "no_slider"
        result["error"] = "无法获取滑块位置"
        return result

    sx = box["x"] + box["width"] / 2
    sy = box["y"] + box["height"] / 2

    # headless 无窗口，系统级鼠标无处可点，直接走 CDP（这也是本机能通过的路径，
    # 且不需要桌面、关掉远程桌面照样跑）。只有有头 Windows 才尝试系统级真实鼠标。
    if (not headless) and os.name == "nt":
        used_os = _os_drag(page, sx, sy, distance, log)
    else:
        used_os = False
    if not used_os:
        _cdp_drag(page, sx, sy, distance, log)

    # 校验滑块是否真的被拖走：区分「坐标错、根本没拖到」和「拖到了但被判机器」。
    try:
        box2 = page.locator(".geetest_slider_button").first.bounding_box()
        if box2 and box:
            moved = box2["x"] - box["x"]
            log(f"拖动后滑块位移={moved:.1f}px (目标 {distance:.1f}px, 方式="
                f"{'OS真实鼠标' if used_os else 'CDP合成'})")
            if moved < distance * 0.6:
                log("警告: 滑块位移明显小于目标，没拖到位（多半是坐标/校准问题）")
    except Exception:
        pass

    result["stage"] = "wait_result"
    try:
        page.wait_for_function(
            "window.__result !== null || window.__error !== null", timeout=8000)
    except Exception:
        pass

    cap = page.evaluate("window.__result")
    err = page.evaluate("window.__error")
    if cap:
        result.update({
            "success": True,
            "validate": cap.get("geetest_validate", ""),
            "seccode": cap.get("geetest_seccode", ""),
            "challenge": cap.get("geetest_challenge", ""),
            "error": "",
            "stage": "success",
        })
        log(f"验证通过 distance={distance} validate={result['validate'][:24]}...")
    else:
        # 抓一下页面上的提示，便于判断是「拼合失败」还是「行为异常」
        tip = ""
        try:
            tip = page.locator(".geetest_result_title").first.inner_text(timeout=1000)
        except Exception:
            pass
        result["stage"] = "verify_failed"
        result["error"] = str(err) if err else (tip or "验证未通过")
        log(f"验证失败 distance={distance} tip={tip!r} err={err!r}")
    return result


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("用法: python playwright_slide.py <gt> <challenge> [headful]")
        sys.exit(1)
    gt_arg, challenge_arg = sys.argv[1], sys.argv[2]
    headful_arg = "headful" in sys.argv
    out = solve_slide_with_playwright(gt_arg, challenge_arg, headless=not headful_arg)
    print("\n结果:")
    for k, v in out.items():
        print(f"  {k}: {str(v)[:100]}")
