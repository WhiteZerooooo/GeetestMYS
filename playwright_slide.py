"""Playwright 版极验滑块（V6 / type=multilink）求解器。

思路：不逆向 w 参数，直接让浏览器加载极验官方 JS，由它自己完成
设备指纹、w 生成与加密；我们只负责两件事：

1. 在页面里用 canvas 像素差找出缺口位置（极验 V6 的图是乱序切片，
   但浏览器已经把切片拼回 canvas，所以直接读 canvas 即可，无需 ddddocr）；
2. 用拟人轨迹拖动滑块。

关键点（踩过的坑）：
- 加载器必须是 gt.0.4.9.js（gt.0.js 是 404），且 api_server 必须为 apiv6.geetest.com；
- 米游社这个 gt 的 gettype.php 恒返回 fullpage，真正的验证类型由 ajax.php 决定，
  所以要先点「点击按钮进行验证」，等它自己加载 slide 库并渲染出滑块。
"""
import os
import random
import shutil
import time
from typing import Optional

_playwright_available = None
_sync_playwright = None

LOADER_JS = "https://static.geetest.com/static/js/gt.0.4.9.js"
CORE_JS = "https://static.geetest.com/static/js/geetest.6.0.9.js"
API_SERVER = "apiv6.geetest.com"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")


def _find_chrome() -> Optional[str]:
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
window.initGeetest({
  gt: "%s", challenge: "%s", offline: false, new_captcha: false,
  product: "embed", width: "100%%", lang: "zh-cn", https: true,
  protocol: "https://", api_server: "%s"
}, function (obj) {
  window.__obj = obj;
  obj.appendTo("#captcha");
  obj.onReady(function () { window.__ready = true; });
  obj.onSuccess(function () { window.__result = obj.getValidate(); });
  obj.onError(function (e) { window.__error = e; });
});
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
  let minX = w, maxX = -1, minY = h, maxY = -1, count = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      const d = Math.abs(a[i] - b[i]) + Math.abs(a[i + 1] - b[i + 1]) + Math.abs(a[i + 2] - b[i + 2]);
      if (d > 70) {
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
  const rect = bg.getBoundingClientRect();
  return {
    w, h, count, minX, maxX, minY, maxY, left, fullNonZero, bgNonZero,
    cssW: rect.width, cssH: rect.height,
    scale: rect.width / w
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
        t += random.uniform(0.008, 0.02)
        track.append([cur, random.uniform(-0.8, 0.8), t])
    # 回正到真实距离
    back = target - total
    if back > 0:
        cur = total
        t += random.uniform(0.03, 0.07)
        track.append([cur, random.uniform(-0.6, 0.6), t])
    return track


def solve_slide_with_playwright(
    gt: str,
    challenge: str,
    headless: bool = True,
    timeout: int = 30000,
) -> dict:
    """用浏览器求解极验滑块。

    Returns:
        {success, validate, seccode, challenge, error, stage, distance}
        validate/seccode/challenge 取自 getValidate()，其中 challenge 可能已被
        极验追加后缀，调用方应使用返回的 challenge 提交。
    """
    result = {
        "success": False,
        "validate": "",
        "seccode": "",
        "challenge": "",
        "error": "",
        "stage": "init",
        "distance": 0,
    }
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
                "--disable-gpu",
                "--disable-software-rasterizer",
                "--js-flags=--max-old-space-size=128",
                "--disable-extensions",
                "--disable-background-networking",
                "--disable-sync",
                "--disable-translate",
                "--no-first-run",
                "--disable-blink-features=AutomationControlled",
                "--mute-audio",
            ]
            # 注意：不要加 --single-process。实测在 Linux 容器里会导致 CDP 连接失败、
            # 浏览器直接崩溃（表现为连缺口检测都走不到），内存收益不值得。
            launch_kwargs = {"headless": headless, "args": args}
            chrome = _find_chrome()
            if chrome:
                launch_kwargs["executable_path"] = chrome
            browser = p.chromium.launch(**launch_kwargs)
            try:
                ctx = browser.new_context(
                    viewport={"width": 1280, "height": 900},
                    user_agent=UA,
                    locale="zh-CN",
                    timezone_id="Asia/Shanghai",
                )
                ctx.add_init_script("""
                    Object.defineProperty(navigator, 'webdriver', { get: () => undefined });
                    Object.defineProperty(navigator, 'languages', { get: () => ['zh-CN', 'zh', 'en'] });
                    window.chrome = { runtime: {} };
                """)
                page = ctx.new_page()

                result["stage"] = "load_page"
                page.set_content(_build_page_html(gt, challenge),
                                 wait_until="domcontentloaded", timeout=timeout)

                # 等组件就绪
                try:
                    page.wait_for_function("window.__ready === true || window.__error !== null",
                                           timeout=15000)
                except Exception:
                    pass
                if page.evaluate("window.__error"):
                    result["stage"] = "captcha_error"
                    result["error"] = str(page.evaluate("window.__error"))
                    return result
                if not page.evaluate("window.__ready"):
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
                try:
                    page.wait_for_selector(".geetest_slider_button", state="visible", timeout=15000)
                except Exception:
                    result["stage"] = "no_slider"
                    result["error"] = "未出现滑块（可能不是滑块类型）"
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
                            if info.get("left") == prev_left:
                                stable += 1
                                if stable >= 2:
                                    break
                            else:
                                prev_left = info.get("left")
                                stable = 0
                    time.sleep(0.4)
                log(f"缺口检测: {info}")
                if not info or info.get("error"):
                    result["stage"] = "detect_failed"
                    result["error"] = f"缺口检测失败: {info}"
                    return result
                if info.get("left", -1) < 0:
                    result["stage"] = "detect_failed"
                    result["error"] = f"未找到缺口: {info}"
                    return result

                distance = round(info["left"] * info["scale"], 1)
                result["distance"] = distance
                # 失败时随响应返回检测详情，便于定位是「缺口坐标错」还是「行为被判机器」
                result["detect"] = {
                    "w": info.get("w"), "h": info.get("h"), "left": info.get("left"),
                    "scale": round(info.get("scale", 1), 4),
                    "count": info.get("count"), "fullNonZero": info.get("fullNonZero"),
                    "bgNonZero": info.get("bgNonZero"),
                }
                result["stage"] = "drag"

                box = page.locator(".geetest_slider_button").first.bounding_box()
                if not box:
                    result["stage"] = "no_slider"
                    result["error"] = "无法获取滑块位置"
                    return result

                sx = box["x"] + box["width"] / 2
                sy = box["y"] + box["height"] / 2
                page.mouse.move(sx, sy)
                time.sleep(random.uniform(0.05, 0.12))
                page.mouse.down()
                time.sleep(random.uniform(0.04, 0.1))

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
                return result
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
