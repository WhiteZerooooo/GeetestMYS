from flask import Flask, request, jsonify
import os
import numpy as np
import time
from PIL import Image
from io import BytesIO
import requests
import onnxruntime as ort
import re
import json
import execjs
import random
import asyncio
import traceback

app = Flask(__name__)

# 使用会话对象
sessionGet = requests.Session()
sessionGet.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "cookie": "",
})

# 加载onnx模型
current_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(current_dir, 'model', 'resnet18.onnx')

_ort_session = None
_ort_input = None


def get_ort_session():
    """懒加载九宫格模型。

    云端小内存实例（如 512MB）里，模型常驻会挤占 Chromium 的空间，
    导致滑块求解时 renderer 被 OOM 杀掉（Target crashed）。
    """
    global _ort_session, _ort_input
    if _ort_session is None:
        t = time.time()
        opts = ort.SessionOptions()
        # 云端 CPU 配额很小，线程开多了反而互相抢
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        _ort_session = ort.InferenceSession(model_path, sess_options=opts)
        _ort_input = _ort_session.get_inputs()[0].name
        print("加载九宫格模型，耗时:", time.time() - t)
    return _ort_session, _ort_input

# 尝试加载 playwright 用于 V6 滑块（浏览器方案，主方案）
playwright_available = False
try:
    from playwright_slide import is_playwright_available, solve_slide_with_playwright
    playwright_available = is_playwright_available()
    if playwright_available:
        print("Playwright 滑块模块加载成功（浏览器方案，兜底用）")
    else:
        print("提示: Playwright 不可用，如需使用浏览器方案请安装: pip install playwright && playwright install chromium")
except ImportError as e:
    print(f"提示: playwright_slide 模块未加载: {e}")
except Exception as e:
    print(f"Playwright 模块加载失败: {e}")

# 尝试加载 gtlv 用于极验 V3 点选(文字点选/fullpage/word) + 滑块验证
# gtlv 支持自动判断验证码类型（click 或 slide）
gtlv_available = False
gtlv_client = None
try:
    # pyrefly: ignore[missing-import]
    from gtlv import Client
    # pyrefly: ignore[missing-import]
    from gtlv._http import HttpClient as GtlvHttpClient
    gtlv_available = True
    print("gtlv 模块加载成功 (支持 click 文字点选 + slide 滑块，自动判型)")
except ImportError:
    print("提示: 未安装 gtlv。")
    print("      gtlv 支持极验 V3 文字点选(fullpage/word)和滑块验证，自动判型，准确率高。")
    print("      请执行: pip install gtlv")
except Exception as e:
    print(f"gtlv 加载失败: {e}")

# 尝试加载 wulu-geetest-bypass 用于极验 V4 连线(match/multilink)验证码
wulu_available = False
try:
    # pyrefly: ignore[missing-import]
    from wulu_geetest_bypass import Geetest as WuluGeetest
    wulu_available = True
    print("wulu-geetest-bypass V4验证模块加载成功")
except ImportError:
    print("提示: 未安装 wulu-geetest-bypass，连线(multilink)验证码功能将不可用。")
    print("      如需使用连线验证码功能，请执行: pip install wulu-geetest-bypass[all]")
except Exception as e:
    print(f"wulu-geetest-bypass 加载失败: {e}")

badtime = 0


def convert_png_to_jpg(png_bytes: bytes) -> bytes:
    """在内存中将 PNG 字节流转换为 JPG 格式的字节流（处理透明背景）"""
    png_image = Image.open(BytesIO(png_bytes))
    output_bytes = BytesIO()

    if png_image.mode == 'RGBA':
        # 创建白色背景并粘贴
        white_bg = Image.new("RGB", png_image.size, (255, 255, 255))
        white_bg.paste(png_image, (0, 0), png_image)
        jpg_image = white_bg
    else:
        jpg_image = png_image.convert("RGB")

    jpg_image.save(output_bytes, format="JPEG")
    return output_bytes.getvalue()


def crop_image(image_bytes, coordinates):
    """在内存中裁剪九宫格图片碎片"""
    img = Image.open(BytesIO(image_bytes))
    width, height = img.size
    grid_width = width // 3
    grid_height = height // 3
    cropped_images = []
    for coord in coordinates:
        y, x = coord
        left = (x - 1) * grid_width
        upper = (y - 1) * grid_height
        right = left + grid_width
        lower = upper + grid_height
        box = (left, upper, right, lower)
        cropped_img = img.crop(box)
        cropped_images.append(cropped_img)
    return cropped_images


@app.errorhandler(Exception)
def handle_exception(e):
    # 返回错误码201和错误信息
    return jsonify({"error": str(e)}), 201


# ============================================================
# 九宫格 (nine) 验证码 - 原有功能
# ============================================================

@app.route('/nine', methods=['GET'])
def nine():
    global badtime
    gt = request.args.get('gt')
    challenge = request.args.get('challenge')
    badtime = 0
    validate = Geetest(gt, challenge)

    # 构造响应数据
    res = {
        "gt": gt,
        "challenge": challenge,
        "validate": validate
    }
    
    response_data = {
        "msg": "",
        "data": res
    }
    
    return jsonify(response_data)


def process_image_from_url(image_url):
    """从网络下载验证码大图，在内存中完成无黑边拼接和图标裁剪，返回相应的字节流"""
    # 下载图片
    response = requests.get(image_url)
    img = Image.open(BytesIO(response.content))

    # 裁剪主图和左下角图标
    upper_part = img.crop((0, 0, 344, 344))
    bottom_left_part = img.crop((0, 344, 40, 384))
    
    black_edge_width = 4
    tile_size = 344 // 3
    clean_tile_size = tile_size - 2 * black_edge_width

    # 新的无黑边九宫格图像大小
    new_image_size = clean_tile_size * 3
    new_img = Image.new('RGB', (new_image_size, new_image_size))

    # 裁剪和去除黑边并拼接九宫格
    for i in range(3):  # 行
        for j in range(3):  # 列
            left = j * tile_size + black_edge_width
            upper = i * tile_size + black_edge_width
            right = (j + 1) * tile_size - black_edge_width
            lower = (i + 1) * tile_size - black_edge_width
            tile = upper_part.crop((left, upper, right, lower))
            new_left = j * clean_tile_size
            new_upper = i * clean_tile_size
            new_img.paste(tile, (new_left, new_upper))

    # 处理后的主图转换为 JPEG 字节流
    bg_io = BytesIO()
    new_img.save(bg_io, format="JPEG")
    bg_bytes = bg_io.getvalue()

    # 图标保存为 PNG 字节流
    icon_io = BytesIO()
    bottom_left_part.save(icon_io, format="PNG")
    icon_bytes = icon_io.getvalue()

    return icon_bytes, bg_bytes


def predict_onnx(icon_image, bg_image):
    coordinates = [
        [1, 1],
        [1, 2],
        [1, 3],
        [2, 1],
        [2, 2],
        [2, 3],
        [3, 1],
        [3, 2],
        [3, 3],
    ]

    def cosine_similarity(vec1, vec2):
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        dot_product = np.dot(vec1, vec2)
        norm_vec1 = np.linalg.norm(vec1)
        norm_vec2 = np.linalg.norm(vec2)
        similarity = dot_product / (norm_vec1 * norm_vec2)
        return similarity

    def data_transforms(image):
        image = image.resize((224, 224))
        image_array = np.array(image)
        image_array = image_array.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        image_array = (image_array - mean) / std
        image_array = np.transpose(image_array, (2, 0, 1))
        return image_array

    target_images = []
    target_images.append(data_transforms(Image.open(BytesIO(icon_image))))
    bg_images = crop_image(bg_image, coordinates)
    for bg_img_part in bg_images:
        target_images.append(data_transforms(bg_img_part))
    
    start_time = time.time()
    ort_session, ort_input = get_ort_session()
    outputs = ort_session.run(None, {ort_input: target_images})[0]
    scores = []
    for i, out_put in enumerate(outputs):
        if i == 0:
            target_output = out_put
        else:
            similarity = cosine_similarity(target_output, out_put)
            scores.append(similarity)
            
    print("相似度评分:", scores)
    indexed_arr = list(enumerate(scores))
    index_to_grid = {
        0: "1_1", 1: "2_1", 2: "3_1", 3: "1_2", 4: "2_2", 
        5: "3_2", 6: "1_3", 7: "2_3", 8: "3_3"
    }
    filtered_arr = [item for item in indexed_arr if item[1] > 0.4]
    mapped_arr = [index_to_grid[item[0]] for item in filtered_arr]
    result = ','.join(mapped_arr)
    print(f"识别完成 {result}，耗时: {time.time() - start_time:.4f}s")
    return result


def Geetest(gt, challenge, c=[], s="", isRe=False):
    data = {}
    if isRe:
        ts = int(time.time() * 1000)
        url = f"https://api.geevisit.com/refresh.php?gt={gt}&challenge={challenge}&lang=zh-cn&type=click&callback=geetest_{ts}"
        res = sessionGet.get(url)
        match = re.search(r'geetest_\d+\((.*)\)', res.text, re.DOTALL)
        json_str = match.group(1)
        data = json.loads(json_str)
        print(json.dumps(data, indent=4, ensure_ascii=False))
    else:
        ts = int(time.time() * 1000)
        url = f"https://api.geetest.com/get.php?gt={gt}&challenge={challenge}&lang=zh-cn&pt=0&client_type=web&callback=geetest_{ts}"
        res = sessionGet.get(url)
        match = re.search(r'geetest_\d+\((.*)\)', res.text, re.DOTALL)
        json_str = match.group(1)
        data = json.loads(json_str)
        print(json.dumps(data, indent=4, ensure_ascii=False))

        ts = int(time.time() * 1000)
        url = f"https://api.geevisit.com/ajax.php?gt={gt}&challenge={challenge}&lang=zh-cn&pt=0&client_type=web&callback=geetest_{ts}"
        res = sessionGet.get(url)
        match = re.search(r'geetest_\d+\((.*)\)', res.text, re.DOTALL)
        json_str = match.group(1)
        data = json.loads(json_str)
        print(json.dumps(data, indent=4, ensure_ascii=False))

        ts = int(time.time() * 1000)
        url = f"https://api.geevisit.com/get.php?is_next=true&type=click&gt={gt}&challenge={challenge}&lang=zh-cn&https=false&protocol=https://&offline=false&product=embed&api_server=api.geetest.com&isPC=true&autoReset=true&width=100%25&callback=geetest_{ts}"
        res = sessionGet.get(url)
        match = re.search(r'geetest_\d+\((.*)\)', res.text, re.DOTALL)
        json_str = match.group(1)
        data = json.loads(json_str)
        print(json.dumps(data, indent=4, ensure_ascii=False))
        c = data["data"]['c']
        s = data["data"]['s']

    pic: str = 'https://static.geetest.com' + data["data"]['pic']

    # 纯内存获取和处理图片
    icon_bytes, bg_bytes = process_image_from_url(pic)
    icon_image = convert_png_to_jpg(icon_bytes)
    poses = predict_onnx(icon_image, bg_bytes)
    
    if poses == "":
        poses = "1_1"
    return do_verify(poses, pic, gt, challenge, c, s)


def do_verify(codes, pic, gt, challenge, c, s):
    global badtime
    stringCodes = codes
    print(
        f'处理后坐标: {stringCodes}',
        f'图片地址: {pic}',
        f'gt:{gt}, challenge:{challenge}',
        f'c: {c}, s: {s}', sep='\n',
    )

    # 动态拼接主脚本所在路径，安全载入 main.js
    js_path = os.path.join(current_dir, 'main.js')
    with open(js_path, 'r', encoding='utf-8') as f:
        js_content = f.read()

    w = execjs.compile(js_content).call(
        'get_w',
        stringCodes, pic, gt, challenge, c, s
    )
    print(f'轨迹: {w}')

    time.sleep(2)
    ts = int(time.time() * 1000)
    url = f"https://api.geevisit.com/ajax.php?gt={gt}&challenge={challenge}&lang=zh-cn&pt=0&client_type=web&w={w}&callback=geetest_{ts}"
    res = sessionGet.get(url)
    match = re.search(r'geetest_\d+\((.*)\)', res.text, re.DOTALL)
    json_str = match.group(1)
    data = json.loads(json_str)
    print("验证返回：\n", json.dumps(data, indent=4, ensure_ascii=False))

    time.sleep(random.randint(1, 3))
    if data["data"]["result"] != "fail":
        validate = data["data"]["validate"]
        return validate
    else:
        badtime += 1
        if badtime < 10:
            return Geetest(gt, challenge, c, s, True)
        else:
            return ""


# ============================================================
# gtlv 通用 V3 求解 (click 文字点选/fullpage + slide 滑块，自动判型)
# ============================================================

# 已知的 GeeTest V3 接口阶段映射（用于日志）
_GEESTEST_STAGES = {
    "/get.php": {
        "has_gt_only": "get_cs",          # api.geetest.com/get.php  取 c/s
        "has_type_click": "get_click_img", # geevisit/get.php?type=click  取点选图
        "has_type_slide": "get_slide_params", # geevisit/get.php?type=slide  取滑块参数
    },
    "/ajax.php": {
        "no_w": "get_type",               # geevisit/ajax.php (无w)   取类型
        "has_w": "verify",                # geevisit/ajax.php (有w)   提交验证
    },
    "/refresh.php": "refresh_click",      # geevisit/refresh.php     点选换图
}


def _classify_stage(url, params):
    """根据 URL 和参数判断 GeeTest 请求阶段，用于日志。"""
    from urllib.parse import urlparse
    path = urlparse(url).path
    params = params or {}

    if path == "/refresh.php":
        return "refresh_click"
    if path == "/get.php":
        if "type" in params:
            t = params["type"]
            if t == "click":
                return "get_click_image"
            if t == "slide":
                return "get_slide_params"
        if "api.geetest.com" in url:
            return "get_cs"
        return "get_unknown"
    if path == "/ajax.php":
        if "w" in params:
            return "verify"
        return "get_type"
    return path.lstrip("/") or "unknown"


class GtlvJsonpCompatClient:
    """GeeTest JSONP 兼容 + 诊断日志 HTTP 客户端。

    功能：
    1. 将 GeeTest 顶层字段的 JSONP 响应包装为 gtlv 期望的 {"data": ...} 结构
    2. 按阶段记录请求摘要（URL、响应状态、关键错误字段）
    3. 检测错误响应并提前记录，避免 gtlv 报出含义不明的字段错误
    4. 不记录 Cookie / Authorization 等敏感头
    """

    def __init__(self):
        self.http = GtlvHttpClient()
        self.last_stage = None
        self.last_error_info = None  # (stage, result, message, payload_keys)

    async def get(self, url, params=None):
        stage = _classify_stage(url, params)
        self.last_stage = stage

        response = await self.http.get(url, params=params)
        body = response.text.strip()

        # 尝试解析 JSONP 载荷
        start = body.find('(')
        end = body.rfind(')')
        if start < 0 or end <= start:
            print(f"[gtlv:{stage}] 非 JSONP 响应，长度={len(body)}", flush=True)
            return response

        try:
            payload = json.loads(body[start + 1:end])
        except (json.JSONDecodeError, TypeError):
            print(f"[gtlv:{stage}] JSONP 解析失败，前80字={body[:80]!r}", flush=True)
            return response

        if not isinstance(payload, dict):
            return response

        # --- 错误检测（在包装之前）---
        result_val = payload.get("result", "")
        message_val = payload.get("message", "")
        payload_keys = sorted(payload.keys())

        is_error_response = False
        error_reason = ""

        # 明确的失败标记
        if result_val and result_val not in ("success", "ok", "0"):
            is_error_response = True
            error_reason = f"result={result_val!r}"
        if message_val and message_val not in ("success", "ok", ""):
            is_error_response = True
            error_reason = (error_reason + ", " if error_reason else "") + f"message={message_val!r}"

        # 已知字段缺失（极有可能是错误响应）
        if stage in ("get_slide_params", "get_click_image"):
            if "pic" not in payload and "bg" not in payload and "fullbg" not in payload:
                # 没有图片相关字段，大概率是错误
                if not is_error_response:
                    is_error_response = True
                    error_reason = f"missing image fields, keys={payload_keys}"

        if is_error_response:
            self.last_error_info = (stage, result_val, message_val, payload_keys)
            print(
                f"[gtlv:{stage}] ⚠ GeeTest 返回错误: {error_reason} "
                f"(keys={payload_keys})",
                flush=True,
            )

        # --- JSONP data 包装兼容 ---
        if "data" not in payload:
            wrapped = {"data": payload}
            new_body = (
                body[:start + 1]
                + json.dumps(wrapped, separators=(",", ":"))
                + body[end:]
            )
            response.content = new_body.encode("utf-8")
            action = "包装为data" if not is_error_response else "包装为data(错误响应)"
            print(f"[gtlv兼容] 阶段 {stage}: 顶层 JSONP → {action}", flush=True)

        return response

    async def aclose(self):
        await self.http.aclose()


def probe_captcha_type(gt, challenge, timeout=8):
    """查询 challenge 的真实验证码类型（不消耗 challenge）。

    注意：gettype.php 返回的是控件默认类型（这个 gt 恒为 fullpage），
    真实类型要看 ajax.php 的 result 字段（slide / click / ...）。
    失败返回 None。
    """
    try:
        r = requests.get(
            "https://api.geevisit.com/ajax.php",
            params={
                "gt": gt,
                "challenge": challenge,
                "lang": "zh-cn",
                "callback": "geetest_%d" % int(time.time() * 1000),
            },
            headers={"User-Agent": sessionGet.headers.get("User-Agent", "")},
            timeout=timeout,
        )
        text = r.text.strip()
        m = re.match(r"^[^(]+\((.*)\)$", text, re.S)
        if m:
            text = m.group(1)
        data = json.loads(text)
        return (data.get("data") or {}).get("result")
    except Exception as e:
        print(f"[probe] 类型探测失败: {e}", flush=True)
        return None


def gtlv_solve(gt, challenge, max_attempts=2):
    """使用 gtlv 进行极验 V3 验证（自动判断类型：click 或 slide）。

    参数:
        gt: 极验 gt
        challenge: 极验 challenge
        max_attempts: 最大尝试次数。注意：
                      - 点选(click): 重试有效（通过 refresh.php 换图）
                      - 滑块(slide): 验证失败后 challenge 被消耗，重试无效
                      建议: 已知是点选用 3，已知是滑块用 1，自动判型用 1
                      （自动判型用 1 可避免滑块失败后的迷惑性错误）
        known_type: 可选，已知的验证码类型（'click'/'slide'/None）。
                    用于更准确的错误归因和重试建议。

    返回: dict，包含：
        validate: 成功时为 validate 字符串，失败时为空串
        captcha_type: "click" / "slide" / "unknown"
        stage: 失败时停在哪个阶段（成功时为 "verify"）
        error: 错误信息（成功时为空串）
        challenge_expired: bool，是否因 challenge 已消耗而失败
        retry_hint: 建议的下一步操作描述
    """
    result_info = {
        "validate": "",
        "captcha_type": "unknown",
        "stage": "init",
        "error": "",
        "challenge_expired": False,
        "retry_hint": "",
        "challenge": challenge,
    }

    async def _solve():
        compat = GtlvJsonpCompatClient()
        async with Client(http_client=compat, max_attempts=max_attempts) as client:
            result = await client.solve(gt, challenge)
            return result

    try:
        result = asyncio.run(_solve())
        result_info["validate"] = result.validate if hasattr(result, "validate") else ""
        result_info["captcha_type"] = (
            result.captcha_type if hasattr(result, "captcha_type") else "unknown"
        )
        result_info["stage"] = "verify"
        print(
            f"[gtlv] ✅ 验证成功: type={result_info['captcha_type']}, "
            f"validate_len={len(result_info['validate'])}",
            flush=True,
        )
        return result_info

    except Exception as e:
        exc_name = type(e).__name__
        exc_msg = str(e)

        # 获取最后阶段信息（如果有的话）
        # 注意：因为 asyncio.run 后 compat 对象已销毁，我们无法直接拿到 last_stage
        # 但日志已经在请求过程中打印了
        result_info["error"] = f"{exc_name}: {exc_msg}"

        # 分类错误
        # pyrefly: ignore[missing-import]
        from gtlv.exceptions import (
            ProtocolError,
            VerificationError,
            UnsolvableImageError,
            UnsupportedCaptchaTypeError,
        )

        if isinstance(e, VerificationError):
            result_info["stage"] = "verify"
            result_info["error"] = (
                f"VerificationError: result={getattr(e, 'result', '?')!r}, "
                f"message={getattr(e, 'message', '?')!r}"
            )
            # 验证失败 → challenge 已消耗，不能再用同一 challenge 重试
            result_info["challenge_expired"] = True
            result_info["retry_hint"] = "验证答案错误，请重新获取 challenge 后重试"
            print(
                f"[gtlv] ❌ 验证失败: result={getattr(e, 'result', '?')!r}, "
                f"message={getattr(e, 'message', '?')!r} → challenge 已消耗",
                flush=True,
            )

        elif isinstance(e, ProtocolError):
            # 协议错误：可能是 JSONP 结构问题、字段缺失、challenge 过期等
            msg_lower = exc_msg.lower()
            if "c" in msg_lower and "byte" in msg_lower:
                # "field 'c' is not a byte array"
                # → 典型场景：滑块验证失败后重试，challenge 已被消耗
                #   （极验在 verify 失败后会标记 challenge 为已使用，
                #    再次调 /get.php?type=slide 返回错误对象，无 c 字段）
                result_info["stage"] = "verify (retry failed: c missing)"
                result_info["captcha_type"] = "slide"
                result_info["challenge_expired"] = True
                result_info["error"] = (
                    "VerificationFailedThenConsumed: "
                    "滑块验证答案错误，重试时 challenge 已被极验标记为已使用，"
                    "无法获取新的滑块参数。"
                )
                result_info["retry_hint"] = (
                    "滑块验证失败后 challenge 会被消耗，不能重试。"
                    "请重新获取 challenge 后再试。"
                )
                print(
                    "[gtlv] ❌ 滑块验证失败 → challenge 已消耗 → 重试时 c 字段缺失",
                    flush=True,
                )
                print(
                    "       原因: 第 1 次 verify 返回 fail（答案错误），"
                    "第 2 次 get_slide_params 返回错误对象（challenge 已用）",
                    flush=True,
                )
            elif "data object" in msg_lower or "jsonp" in msg_lower:
                result_info["stage"] = "jsonp_parse"
                result_info["retry_hint"] = "JSONP 响应解析失败，请检查网络或 gt/challenge"
                print(f"[gtlv] ❌ JSONP 解析错误: {exc_msg}", flush=True)
            else:
                result_info["stage"] = "protocol"
                result_info["retry_hint"] = "协议错误，请检查 gt/challenge 是否有效"
                print(f"[gtlv] ❌ 协议错误: {exc_msg}", flush=True)

        elif isinstance(e, UnsolvableImageError):
            result_info["stage"] = "solve_image"
            result_info["retry_hint"] = "图片无法识别，可能是新类型或干扰过强，请重试"
            print(f"[gtlv] ❌ 图片求解失败: {exc_msg}", flush=True)

        elif isinstance(e, UnsupportedCaptchaTypeError):
            result_info["stage"] = "get_type"
            captcha_type = getattr(e, "captcha_type", "?")
            result_info["captcha_type"] = str(captcha_type)
            result_info["retry_hint"] = (
                f"不支持的验证码类型 {captcha_type!r}。"
                f"gtlv 仅支持 click 和 slide 两种 V3 类型。"
            )
            print(f"[gtlv] ❌ 不支持的验证码类型: {captcha_type!r}", flush=True)

        else:
            result_info["stage"] = "unknown"
            result_info["retry_hint"] = "未知错误，请查看日志"
            print(f"[gtlv] ❌ 未知错误: {exc_name}: {exc_msg}", flush=True)
            traceback.print_exc()

        return result_info


@app.route('/click', methods=['GET'])
@app.route('/fullpage', methods=['GET'])
@app.route('/word', methods=['GET'])
def click():
    """文字点选(全屏/word/fullpage)验证码接口（V3）
    
    使用 gtlv 自动识别并求解文字点选验证码。
    接口别名: /click, /fullpage, /word
    
    参数:
        gt: 极验 gt 参数
        challenge: 极验 challenge 参数
    
    返回:
        validate: 验证通过后的 validate 字符串
        captcha_type: 验证码类型 (click/slide)
        stage: 失败时停在哪个阶段
        error: 错误信息
        challenge_expired: challenge 是否已消耗
        retry_hint: 重试建议
    """
    gt = request.args.get('gt')
    challenge = request.args.get('challenge')
    
    if not gt or not challenge:
        return jsonify({"error": "gt 和 challenge 参数不能为空"}), 400
    
    if not gtlv_available:
        return jsonify({
            "error": "文字点选验证模块未安装",
            "hint": "请执行: pip install gtlv",
            "note": "文字点选(fullpage/word)验证码基于 gtlv，使用 YOLO 检测 + 特征匹配"
        }), 500
    
    # 点选有 refresh.php，可以重试（max_attempts=3 有 2 次换图机会）
    result = gtlv_solve(gt, challenge, max_attempts=3)
    
    res = {
        "gt": gt,
        "challenge": challenge,
        "validate": result["validate"],
        "captcha_type": result["captcha_type"],
        "stage": result["stage"],
        "error": result["error"],
        "challenge_expired": result["challenge_expired"],
        "retry_hint": result["retry_hint"],
    }
    
    return jsonify({"msg": "", "data": res})


@app.route('/auto', methods=['GET'])
@app.route('/gtlv', methods=['GET'])
def auto_solve():
    """自动判型验证接口（V3，基于 gtlv）
    
    自动判断验证码类型（文字点选 click 或滑块 slide）并求解。
    接口别名: /auto, /gtlv
    
    参数:
        gt: 极验 gt 参数
        challenge: 极验 challenge 参数
    
    返回:
        validate: 验证通过后的 validate 字符串
        captcha_type: 自动识别的验证码类型 (click/slide)
        stage: 失败时停在哪个阶段
        error: 错误信息
        challenge_expired: challenge 是否已消耗（滑块失败后为 True）
        retry_hint: 重试建议
    """
    gt = request.args.get('gt')
    challenge = request.args.get('challenge')
    
    if not gt or not challenge:
        return jsonify({"error": "gt 和 challenge 参数不能为空"}), 400
    
    if not gtlv_available and not playwright_available:
        return jsonify({
            "error": "gtlv / playwright 均未安装",
            "hint": "pip install gtlv  或  pip install playwright"
        }), 500
    
    # 先做非破坏性类型探测（ajax.php get_type 不消耗 challenge）。
    # 滑块必须直接走浏览器方案：gtlv(V3) 处理这个 V6 滑块必然失败且会消耗 challenge。
    captcha_type = probe_captcha_type(gt, challenge)
    print(f"[auto] 类型探测: {captcha_type}", flush=True)

    if captcha_type == "slide" and playwright_available:
        print("[auto] 滑块 → Playwright 浏览器方案", flush=True)
        pw_result = solve_slide_with_playwright(gt, challenge, headless=True)
        if pw_result["success"] and pw_result["validate"]:
            return jsonify({"msg": "", "data": {
                "gt": gt,
                "challenge": pw_result.get("challenge") or challenge,
                "validate": pw_result["validate"],
                "seccode": pw_result.get("seccode", ""),
                "captcha_type": "slide",
                "stage": "verify",
                "error": "",
                "challenge_expired": False,
                "retry_hint": "",
                "solver": "playwright",
                "distance": pw_result.get("distance", 0),
            }})
        pw_err = str(pw_result.get("error") or "")
        if (("old challenge" in pw_err) or ("error_02" in pw_err)
                or pw_result.get("stage") in ("verify_failed", "wait_result", "timeout")):
            return jsonify({"msg": "", "data": {
                "gt": gt,
                "challenge": pw_result.get("challenge") or challenge,
                "validate": "",
                "captcha_type": "slide",
                "stage": pw_result.get("stage"),
                "error": pw_result.get("error"),
                "challenge_expired": True,
                "retry_hint": "浏览器方案验证未通过，challenge 已消耗，请重新获取 challenge 后重试",
                "solver": "playwright",
                "distance": pw_result.get("distance", 0),
            }})

    # 自动判型用 max_attempts=1：
    # - 如果是滑块：失败就是失败，重试会因 challenge 消耗而报出迷惑性错误
    # - 如果是点选：1 次也够大部分场景，想要重试请用 /click 接口（max_attempts=3）
    if gtlv_available:
        result = gtlv_solve(gt, challenge, max_attempts=1)
    else:
        result = {
            "validate": "", "captcha_type": "unknown", "stage": "init",
            "error": "gtlv 未安装", "challenge_expired": False,
            "retry_hint": "", "challenge": challenge,
        }
    
    # gtlv 失败且探测不出类型时，再兜底一次浏览器方案。
    # 探测为 slide 时不再兜底：Playwright 已经在前面优先试过，且 gtlv 跑完可能已消耗 challenge
    if (not result["validate"] and playwright_available
            and captcha_type is None):
        print("[auto] gtlv 失败，尝试 Playwright 浏览器方案", flush=True)
        pw_result = solve_slide_with_playwright(gt, challenge, headless=True)
        if pw_result["success"] and pw_result["validate"]:
            result["validate"] = pw_result["validate"]
            result["captcha_type"] = "slide (playwright fallback)"
            result["stage"] = "verify"
            result["error"] = ""
            result["challenge_expired"] = False
            result["retry_hint"] = ""
            result["challenge"] = pw_result.get("challenge", challenge)
    
    res = {
        "gt": gt,
        "challenge": result.get("challenge") or challenge,
        "validate": result["validate"],
        "captcha_type": result["captcha_type"],
        "stage": result["stage"],
        "error": result["error"],
        "challenge_expired": result["challenge_expired"],
        "retry_hint": result["retry_hint"],
    }
    
    return jsonify({"msg": "", "data": res})


# ============================================================
# 滑块 (slide) 验证码 - 新增功能
# ============================================================

@app.route('/slide', methods=['GET'])
def slide():
    """滑块验证码接口
    
    参数:
        gt: 极验 gt 参数
        challenge: 极验 challenge 参数
    
    返回:
        validate: 验证通过后的 validate 字符串
        captcha_type: 验证码类型
        stage: 失败时停在哪个阶段
        error: 错误信息
        challenge_expired: challenge 是否已消耗
        retry_hint: 重试建议
    """
    gt = request.args.get('gt')
    challenge = request.args.get('challenge')
    
    if not gt or not challenge:
        return jsonify({"error": "gt 和 challenge 参数不能为空"}), 400
    
    # 顺序很重要：这个 gt 是极验 V6 滑块，gtlv(V3) 验证失败会把 challenge 消耗掉，
    # 之后的浏览器方案必然报 old challenge。所以滑块优先走 Playwright。
    pw_result = None
    pw_consumed = False
    if playwright_available:
        print("[slide] 优先使用 Playwright 浏览器方案", flush=True)
        pw_result = solve_slide_with_playwright(gt, challenge, headless=True)
        if pw_result["success"] and pw_result["validate"]:
            return jsonify({"msg": "", "data": {
                "gt": gt,
                "challenge": pw_result.get("challenge") or challenge,
                "validate": pw_result["validate"],
                "seccode": pw_result.get("seccode", ""),
                "captcha_type": "slide",
                "stage": "verify",
                "error": "",
                "challenge_expired": False,
                "retry_hint": "",
                "solver": "playwright",
                "distance": pw_result.get("distance", 0),
            }})
        # 已经提交过验证、或极验明确判定 challenge 失效 → 再跑 gtlv 没有意义
        # （gtlv 还会再打一次接口，返回更迷惑的「c 字段缺失」）
        err_text = str(pw_result.get("error") or "")
        challenge_invalid = ("old challenge" in err_text) or ("error_02" in err_text)
        pw_consumed = challenge_invalid or pw_result.get("stage") in (
            "verify_failed", "wait_result", "timeout")
        print(f"[slide] Playwright 失败: stage={pw_result.get('stage')}, "
              f"error={pw_result.get('error')}", flush=True)

    if pw_consumed:
        return jsonify({"msg": "", "data": {
            "gt": gt,
            "challenge": pw_result.get("challenge") or challenge,
            "validate": "",
            "captcha_type": "slide",
            "stage": pw_result.get("stage"),
            "error": pw_result.get("error"),
            "challenge_expired": True,
            "retry_hint": "浏览器方案验证未通过，challenge 已消耗，请重新获取 challenge 后重试",
            "solver": "playwright",
            "distance": pw_result.get("distance", 0),
        }})

    # 优先使用 gtlv（准确率高）
    # 滑块用 max_attempts=1：因为验证失败后 challenge 会被消耗，重试无效
    if gtlv_available:
        result = gtlv_solve(gt, challenge, max_attempts=1)
        
        # 如果 gtlv 返回的类型不是 slide，说明不是滑块验证码
        if result["captcha_type"] != "slide" and result["validate"]:
            print(f"[slide] 注意: gtlv 检测到的类型是 {result['captcha_type']}，不是 slide")

        res = {
            "gt": gt,
            "challenge": challenge,
            "validate": result["validate"],
            "captcha_type": result["captcha_type"],
            "stage": result["stage"],
            "error": result["error"],
            "challenge_expired": result["challenge_expired"],
            "retry_hint": result["retry_hint"],
        }
        return jsonify({"msg": "", "data": res})

    return jsonify({
        "error": "滑块验证模块不可用",
        "hint": "pip install playwright && playwright install chromium",
    }), 500


# ============================================================
# 连线 (match/multilink) 验证码 - 新增功能
# ============================================================
# 注意：连线验证码(match)是极验 V4 的类型
# 使用 wulu-geetest-bypass 库实现

@app.route('/match', methods=['GET'])
@app.route('/multilink', methods=['GET'])
def multilink():
    """连线验证码接口（极验 V4）
    
    参数:
        captcha_id: 极验 V4 captcha_id
        risk_type: 验证类型，默认为 match（连线）
    
    返回:
        lot_number, pass_token, gen_time, captcha_output
    """
    captcha_id = request.args.get('captcha_id') or request.args.get('captchaId')
    risk_type = request.args.get('risk_type', 'match')
    
    if not captcha_id:
        return jsonify({"error": "captcha_id 参数不能为空（极验 V4 使用 captcha_id 而非 gt）"}), 400
    
    if not wulu_available:
        return jsonify({
            "error": "连线验证模块未安装",
            "hint": "请执行: pip install wulu-geetest-bypass[all]",
            "note": "连线(match/multilink)是极验 V4 的验证码类型，需要 captcha_id 而非 gt+challenge"
        }), 500
    
    try:
        result = asyncio.run(solve_with_wulu(captcha_id, risk_type))
        
        if result:
            response_data = {
                "msg": "",
                "data": {
                    "captcha_id": result.get("captcha_id", ""),
                    "lot_number": result.get("lot_number", ""),
                    "pass_token": result.get("pass_token", ""),
                    "gen_time": result.get("gen_time", ""),
                    "captcha_output": result.get("captcha_output", "")
                }
            }
            return jsonify(response_data)
        else:
            return jsonify({
                "msg": "验证失败",
                "data": {
                    "captcha_id": captcha_id,
                    "lot_number": "",
                    "pass_token": "",
                    "gen_time": "",
                    "captcha_output": ""
                }
            })
            
    except Exception as e:
        print(f"连线验证异常: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


async def solve_with_wulu(captcha_id, risk_type='match'):
    """使用 wulu-geetest-bypass 库求解极验 V4 验证码
    
    支持的 risk_type:
        - ai: 静默验证
        - slide: 滑块拼图
        - match: 3x3 连线（即 multilink）
        - winlinze: 五子棋
        - svg_seed: SVG 3x3 图片选择
        - svg_icon: SVG 2x2 图标选择
        - voice: 语音验证
    
    GitHub: https://github.com/wulu007/geetest-bypass
    """
    try:
        g = WuluGeetest(captcha_id=captcha_id, risk_type=risk_type)
        result = await g.resolve(retry=3)
        
        return {
            "captcha_id": result.captcha_id if hasattr(result, 'captcha_id') else captcha_id,
            "lot_number": result.lot_number if hasattr(result, 'lot_number') else "",
            "pass_token": result.pass_token if hasattr(result, 'pass_token') else "",
            "gen_time": result.gen_time if hasattr(result, 'gen_time') else "",
            "captcha_output": result.captcha_output if hasattr(result, 'captcha_output') else ""
        }
    except Exception as e:
        print(f"wulu-geetest-bypass 验证失败: {e}")
        return None


# ============================================================
# 统一接口 - 自动判断验证码类型
# ============================================================

@app.route('/verify', methods=['GET'])
def verify():
    """统一验证接口，根据参数自动判断类型
    
    参数:
        type: 验证码类型 (nine/slide/click/fullpage/word/auto/match/multilink)
        gt: 极验 V3 gt 参数（nine/slide/click 使用）
        challenge: 极验 V3 challenge 参数（nine/slide/click 使用）
        captcha_id: 极验 V4 captcha_id（match/multilink 使用）
    
    示例:
        /verify?type=nine&gt=xxx&challenge=xxx
        /verify?type=slide&gt=xxx&challenge=xxx
        /verify?type=click&gt=xxx&challenge=xxx
        /verify?type=auto&gt=xxx&challenge=xxx
        /verify?type=match&captcha_id=xxx
    """
    verify_type = request.args.get('type', 'nine')
    
    if verify_type == 'nine':
        return nine()
    elif verify_type == 'slide':
        return slide()
    elif verify_type in ('click', 'fullpage', 'word'):
        return click()
    elif verify_type in ('auto', 'gtlv'):
        return auto_solve()
    elif verify_type in ('match', 'multilink'):
        return multilink()
    else:
        return jsonify({"error": f"不支持的验证码类型: {verify_type}"}), 400


# ============================================================
# 健康检查
# ============================================================

@app.route('/health', methods=['GET'])
def health():
    """健康检查接口"""
    return jsonify({
        "status": "ok",
        "modules": {
            "nine": "available",
            "gtlv (click+slide)": "available" if gtlv_available else "unavailable",
            "click/fullpage/word": "available" if gtlv_available else "unavailable",
            "slide": "available" if (playwright_available or gtlv_available) else "unavailable",
            "slide_mode": ("playwright(V6)" if playwright_available
                           else ("gtlv" if gtlv_available else "none")),
            "match/multilink (V4)": "available" if wulu_available else "unavailable"
        }
    })


if __name__ == '__main__':
    print("=" * 60)
    print("GeetestMYS - 极验验证码服务")
    print("=" * 60)
    print(f"九宫格(nine): 已启用 (ONNX ResNet18)")
    if gtlv_available:
        print(f"文字点选(click/fullpage/word): 已启用 (gtlv YOLO+特征匹配)")
    else:
        print(f"文字点选(click/fullpage/word): 未启用 (请安装 gtlv)")
    if playwright_available:
        print(f"滑块(slide): 已启用 (playwright V6 浏览器方案)")
    elif gtlv_available:
        print(f"滑块(slide): 已启用 (gtlv 模式)")
    else:
        print(f"滑块(slide): 未启用 (请安装 playwright)")
    if wulu_available:
        print(f"连线(match/multilink): 已启用 (wulu-geetest-bypass V4)")
    else:
        print(f"连线(match/multilink): 未启用 (请安装 wulu-geetest-bypass[all])")
    print("=" * 60)
    print("API 接口:")
    print("  GET /nine?gt=xxx&challenge=xxx        - 九宫格验证码")
    print("  GET /click?gt=xxx&challenge=xxx       - 文字点选(fullpage/word)")
    print("  GET /fullpage?gt=xxx&challenge=xxx    - 文字点选(别名)")
    print("  GET /word?gt=xxx&challenge=xxx        - 文字点选(别名)")
    print("  GET /slide?gt=xxx&challenge=xxx       - 滑块验证码")
    print("  GET /auto?gt=xxx&challenge=xxx        - 自动判型(click/slide)")
    print("  GET /match?captcha_id=xxx              - 连线验证码(V4)")
    print("  GET /multilink?captcha_id=xxx          - 连线验证码(V4, 别名)")
    print("  GET /verify?type=xxx&...               - 统一接口")
    print("  GET /health                             - 健康检查")
    print("=" * 60)
    
    # 云平台（Koyeb/Render 等）通过 PORT 环境变量指定监听端口
    port = int(os.environ.get("PORT", "8001"))
    # HOST 可限定只监听本机（如部署在共享服务器上时设 127.0.0.1）
    host = os.environ.get("HOST", "0.0.0.0")
    app.run(host=host, port=port)
