"""服务器上人工验证脚本：只开浏览器 + 打印极验响应，拖拽由人完成。

用途：确认「服务器出口 IP 是否被极验风控」。
- 人工拖动也失败、响应里是 error_03 / forbidden → IP 或环境被风控，代码层面救不了；
- 人工拖动能过 → 问题在我们自动化的流程/轨迹，再回来改代码。

用法（在服务器项目目录下）：
    python manual_test.py <gt> <challenge>

challenge 请临时从米游社取一个新鲜的（有效期只有 1~2 分钟），拿到后立刻运行。
"""
import sys
import time

from playwright.sync_api import sync_playwright

from playwright_slide import _build_page_html, _find_chrome

if len(sys.argv) < 3:
    print("用法: python manual_test.py <gt> <challenge>")
    sys.exit(1)

gt, challenge = sys.argv[1], sys.argv[2]
html = _build_page_html(gt, challenge)

with sync_playwright() as p:
    launch_kwargs = {
        "headless": False,
        "args": ["--no-sandbox", "--disable-dev-shm-usage",
                 "--start-maximized", "--disable-blink-features=AutomationControlled"],
    }
    chrome = _find_chrome()
    if chrome:
        launch_kwargs["executable_path"] = chrome
    browser = p.chromium.launch(**launch_kwargs)
    ctx = browser.new_context(viewport={"width": 1280, "height": 900}, locale="zh-CN")
    page = ctx.new_page()

    def on_resp(resp):
        if "geetest.com" in resp.url and ("ajax.php" in resp.url or "get.php" in resp.url):
            try:
                body = resp.text()[:300]
            except Exception:
                body = "<unreadable>"
            print(f"RESP {resp.status} {resp.url[:60]} -> {body}", flush=True)

    page.on("response", on_resp)
    page.route("http://geetest.local/**",
               lambda route: route.fulfill(status=200,
                                           content_type="text/html; charset=utf-8",
                                           body=html))
    page.goto("http://geetest.local/", wait_until="domcontentloaded", timeout=30000)

    print("=" * 60)
    print("浏览器已打开。请像平时一样：点按钮 → 拖动滑块。")
    print("（最多等 5 分钟，或直接关掉浏览器窗口结束）")
    print("=" * 60, flush=True)

    deadline = time.time() + 300
    while time.time() < deadline:
        try:
            res = page.evaluate("window.__result")
            err = page.evaluate("window.__error")
        except Exception:
            print("浏览器已关闭，结束。")
            break
        if res:
            print("\n[结果] 人工拖动通过：", res, flush=True)
            break
        if err:
            print("\n[结果] 组件报错：", err, flush=True)
            break
        time.sleep(1)
    else:
        print("\n[结果] 超时结束，没等到结果。")

    try:
        browser.close()
    except Exception:
        pass
