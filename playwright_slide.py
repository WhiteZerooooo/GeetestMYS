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
- 首次请求偶发「网络不给力」（服务端解不开 w），此时 challenge 未被消耗，
  在同一浏览器上下文里重新初始化并重发请求即可成功，所以整个流程包了重试。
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

# True = headless；False = 有头（服务器上由 xvfb-run 提供虚拟屏）
HEADLESS = False

# 诊断图片输出目录
DIAG_DIR = os.path.join(tempfile.gettempdir(), "geetest_diag")

# 同一浏览器上下文内的最大尝试次数：首次请求偶发失败时重发
MAX_ATTEMPTS = 3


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
<!DOCTYPE html><html><head><meta charset="utf-8">
<script src="%s"></script>
<script src="%s"></script>
</head><body>
<div id="captcha"></div>
<script>
window.__ready = false;
window.__result = null;
window.__error = null;
window.__initCount = 0;
// 极验首次请求偶发「网络不给力」，需要能重新初始化组件后重发请求。
// 复用同一个浏览器上下文，cookie 保留，效果等同真人点「重试」。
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


# 点掉页面上的「重试 / Click to retry」按钮（极验自己弹的，点它等价于重发请求）
_CLICK_RETRY_JS = r"""() => {
  const all = Array.from(document.querySelectorAll('a,span,div,p,button'));
  const cand = all.filter(n => {
    const t = (n.innerText || '').trim();
    if (!t || t.length > 30) return false;
    return t.indexOf('重试') >= 0 || t.toLowerCase().indexOf('retry') >= 0;
  });
  // 取最深的那个（子节点最少），点它才能命中真正的重试按钮
  cand.sort((a, b) => a.querySelectorAll('*').length - b.querySelectorAll('*').length);
  const el = cand[0];
  if (el) { el.click(); return el.innerText.trim(); }
  return '';
}"""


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
    """生成拟人轨迹：先加速后减速，末尾轻微过冲再回正。"""
    track = []
    cur = 0.0
    total = max(int(distance), 1)
    # 过冲 1-4px
    target = total + random.uniform(1, 4)
    t = 0.0
    while cur < target:
        # 前 60% 加速，之后减速
        progress = cur / max(target, 1)
        speed = 1.6 + 9.0 * (1 - progress) if progress < 0.6 else 0.8 + 5.0 * (1 - progress)
        step = max(0.6, speed * random.uniform(0.55, 1.15))
        cur = min(cur + step, target)
        # 每步 14~30ms：整体 1~2s 拖完，太快会被极验行为风控判机器
        t += random.uniform(0.014, 0.03)
        track.append([cur, random.uniform(-0.8, 0.8), t])
    # 回正到真实距离
    back = target - total
    if back > 0:
        cur = total
        t += random.uniform(0.03, 0.07)
        track.append([cur, random.uniform(-0.6, 0.6), t])
    return track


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

    「网络不给力」（服务端解不开 w）不消耗 challenge，所以这里在同一浏览器
    上下文内最多重发 MAX_ATTEMPTS 次请求，行为等同真人点「重试」。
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
            # 小内存实例（512MB）必须瘦身：默认多进程模型下 renderer 常被 OOM 杀掉
            # （表现为 BrowserContext.new_page: Target crashed）
            args = [
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--js-flags=--max-old-space-size=128",
                "--disable-extensions",
                "--disable-background-networking",
                "--disable-sync",
                "--disable-translate",
                "--no-first-run",
                "--disable-blink-features=AutomationControlled",
                "--mute-audio",
            ]
            # 注意：不要加 --disable-gpu / --disable-software-rasterizer。
            # 这两个参数会让 WebGL 直接不可用，而极验会探测 WebGL/Canvas 指纹，
            # 没有 WebGL 的浏览器很容易被判定为机器，verify 直接返回 forbidden。
            # 也不要加 --single-process，实测在 Linux 容器里会导致 CDP 连接失败。
            launch_kwargs = {"headless": headless, "args": args}
            chrome = _find_chrome()
            if chrome:
                launch_kwargs["executable_path"] = chrome
            browser = p.chromium.launch(**launch_kwargs)
            try:
                # UA 必须和真实浏览器版本、真实平台一致：之前固定写 Chrome/120 + Windows，
                # 在 Linux 上 navigator.platform 是 Linux，指纹自相矛盾，容易被判机器
                real_ver = (browser.version or "120.0.0.0")
                major = real_ver.split(".")[0]
                plat = "Windows NT 10.0; Win64; x64" if os.name == "nt" else "X11; Linux x86_64"
                real_ua = (f"Mozilla/5.0 ({plat}) AppleWebKit/537.36 "
                           f"(KHTML, like Gecko) Chrome/{major}.0.0.0 Safari/537.36")
                ctx = browser.new_context(
                    viewport={"width": 1280, "height": 900},
                    user_agent=real_ua,
                    locale="zh-CN",
                    timezone_id="Asia/Shanghai",
                )
                ctx.add_init_script("""
                    Object.defineProperty(navigator, 'webdriver', { get: () => undefined });
                    Object.defineProperty(navigator, 'languages', { get: () => ['zh-CN', 'zh', 'en'] });
                    window.chrome = { runtime: {} };
                """)
                page = ctx.new_page()

                # 记录浏览器指纹，便于判断 forbidden 是环境问题还是 IP 问题
                try:
                    env = page.evaluate("""() => {
                        const c = document.createElement('canvas');
                        const gl = c.getContext('webgl') || c.getContext('experimental-webgl');
                        let ren = '';
                        if (gl) {
                            const d = gl.getExtension('WEBGL_debug_renderer_info');
                            if (d) ren = gl.getParameter(d.UNMASKED_RENDERER_WEBGL);
                        }
                        return {ua: navigator.userAgent, platform: navigator.platform,
                                webgl: !!gl, renderer: ren, cores: navigator.hardwareConcurrency};
                    }""")
                    log(f"环境指纹: {env}")
                except Exception as e:
                    log(f"环境指纹获取失败: {e}")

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

                # 同一浏览器上下文内重发：cookie 保留，等同真人点「重试」
                last = result
                for attempt in range(1, MAX_ATTEMPTS + 1):
                    last = _run_attempt(page, attempt, log)
                    if last["success"]:
                        return last
                    if not last.get("_retry"):
                        last.pop("_retry", None)
                        return last
                    log(f"第 {attempt} 次失败（stage={last['stage']} error={last['error']}），"
                        f"重发请求")
                    time.sleep(random.uniform(0.8, 1.6))
                last.pop("_retry", None)
                return last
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


def _run_attempt(page, attempt: int, log) -> dict:
    """在同一页面里跑一次完整求解；失败时通过 _retry 标记是否需要重发。"""
    result = _new_result()

    # 第 1 次用页面加载时的初始化；之后重新 initGeetest（cookie 保留）
    if attempt > 1:
        try:
            page.evaluate("() => window.__doInit && window.__doInit()")
        except Exception as e:
            log(f"重新初始化失败: {e}")

    # 等组件就绪；期间若弹出「网络不给力 + 重试」就点掉
    result["stage"] = "wait_ready"
    ready = False
    deadline = time.time() + 20
    while time.time() < deadline:
        try:
            st = page.evaluate(
                "() => ({ready: !!window.__ready, err: window.__error, n: window.__initCount})")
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
        clicked = page.evaluate(_CLICK_RETRY_JS)
        if clicked:
            log(f"就绪阶段出现重试按钮，点击: {clicked!r}")
        time.sleep(0.5)
    if not ready:
        if not result["error"]:
            result["stage"] = "not_ready"
            result["error"] = "验证码组件未就绪"
        result["_retry"] = True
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
    # 首次类型探测（ajax.php）偶发 error_03 时，极验会显示
    # 「网络不给力 / Click to retry」而不加载滑块，必须像真人一样点掉重试
    slider_ok = False
    for i in range(5):
        try:
            page.wait_for_selector(".geetest_slider_button", state="visible", timeout=5000)
            slider_ok = True
            break
        except Exception:
            pass
        clicked = page.evaluate(_CLICK_RETRY_JS)
        log(f"未出现滑块（第{i + 1}轮），点击重试: {clicked!r}")
        if not clicked:
            try:
                txt = page.evaluate("() => (document.body.innerText || '').slice(0, 100)")
                log(f"页面文本: {txt!r}")
            except Exception:
                pass
            time.sleep(1.5)
    if not slider_ok:
        result["stage"] = "no_slider"
        result["error"] = "未出现滑块（可能不是滑块类型）"
        result["_retry"] = True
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
        result["_retry"] = True
        return result
    if info.get("left", -1) < 0:
        result["stage"] = "detect_failed"
        result["error"] = f"未找到缺口: {info}"
        result["_retry"] = True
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
        result["_retry"] = True
        return result

    sx = box["x"] + box["width"] / 2
    sy = box["y"] + box["height"] / 2
    # 真人看到图会先停顿一下再下手，太机械容易被行为风控
    time.sleep(random.uniform(1.0, 2.4))
    page.mouse.move(sx, sy)
    time.sleep(random.uniform(0.08, 0.18))
    page.mouse.down()
    time.sleep(random.uniform(0.08, 0.16))

    track = _human_track(distance)
    last_t = 0.0
    for x, dy, t in track:
        page.mouse.move(sx + x, sy + dy, steps=1)
        dt = t - last_t
        last_t = t
        if dt > 0:
            time.sleep(dt)
    time.sleep(random.uniform(0.08, 0.18))
    page.mouse.up()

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
        blob = f"{tip} {err}"
        # 「网络不给力」= 服务端解不开 w，challenge 未消耗，可以重发；
        # 拼合失败/行为异常则是我们自己算错或轨迹被识别，重发也没用
        result["_retry"] = ("网络不给力" in blob or "decrypt" in blob
                            or "error_03" in blob)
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
