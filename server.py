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

app = Flask(__name__)

# 使用会话对象
sessionGet = requests.Session()
sessionGet.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "cookie": "",
})

# 加载onnx模型
start = time.time()
current_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(current_dir, 'model', 'resnet18.onnx')
session = ort.InferenceSession(model_path)
input_name = session.get_inputs()[0].name
print("加载九宫格模型，耗时:", time.time() - start)

# 尝试加载 ddddocr 用于滑块验证码
slide_det = None
try:
    import ddddocr
    slide_det = ddddocr.DdddOcr(det=False, ocr=False)
    print("ddddocr 滑块识别模块加载成功")
except ImportError:
    print("警告: 未安装 ddddocr，滑块验证码功能将不可用。请执行: pip install ddddocr")
except Exception as e:
    print(f"ddddocr 加载失败: {e}")

# 尝试加载 gtlv 用于极验 V3 点选(文字点选/fullpage/word) + 滑块验证
# gtlv 支持自动判断验证码类型（click 或 slide）
gtlv_available = False
gtlv_client = None
try:
    # pyrefly: ignore[missing-import]
    from gtlv import Client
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
slide_badtime = 0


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
    outputs = session.run(None, {input_name: target_images})[0]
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

def gtlv_solve(gt, challenge, max_attempts=3):
    """使用 gtlv 库进行极验 V3 验证（自动判断类型：click 或 slide）
    
    gtlv 支持:
      - click: 文字点选 (fullpage/word/icon)
      - slide: 滑块拼图
    自动识别验证码类型，无需手动指定。
    
    返回: (validate, captcha_type) 元组
    """
    async def _solve():
        async with Client(max_attempts=max_attempts) as client:
            result = await client.solve(gt, challenge)
            validate = result.validate if hasattr(result, 'validate') else ""
            captcha_type = result.captcha_type if hasattr(result, 'captcha_type') else "unknown"
            return validate, captcha_type
    
    try:
        validate, captcha_type = asyncio.run(_solve())
        return validate, captcha_type
    except Exception as e:
        print(f"gtlv 求解失败: {e}")
        return "", str(e)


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
    
    validate, captcha_type = gtlv_solve(gt, challenge, max_attempts=3)
    
    res = {
        "gt": gt,
        "challenge": challenge,
        "validate": validate,
        "captcha_type": captcha_type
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
    """
    gt = request.args.get('gt')
    challenge = request.args.get('challenge')
    
    if not gt or not challenge:
        return jsonify({"error": "gt 和 challenge 参数不能为空"}), 400
    
    if not gtlv_available:
        return jsonify({
            "error": "gtlv 模块未安装",
            "hint": "请执行: pip install gtlv"
        }), 500
    
    validate, captcha_type = gtlv_solve(gt, challenge, max_attempts=3)
    
    res = {
        "gt": gt,
        "challenge": challenge,
        "validate": validate,
        "captcha_type": captcha_type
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
    """
    global slide_badtime
    gt = request.args.get('gt')
    challenge = request.args.get('challenge')
    
    if not gt or not challenge:
        return jsonify({"error": "gt 和 challenge 参数不能为空"}), 400
    
    slide_badtime = 0
    validate = ""
    
    # 优先使用 gtlv；若当前挑战响应不兼容或识别失败，再回退到 ddddocr。
    if gtlv_available:
        validate = slide_with_gtlv(gt, challenge)
        if not validate and slide_det is not None:
            print("gtlv 未能处理当前滑块，回退到 ddddocr 模式")
            validate = slide_with_ddddocr(gt, challenge)
    elif slide_det is not None:
        validate = slide_with_ddddocr(gt, challenge)
    else:
        return jsonify({
            "error": "滑块验证模块未安装，请安装 ddddocr 或 gtlv",
            "hint": "pip install ddddocr  # 基础滑块识别"
        }), 500
    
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


def slide_with_gtlv(gt, challenge):
    """使用 gtlv 库进行滑块验证（推荐，准确率高）
    
    gtlv 是极验 V3 点选与滑动验证码的 Python 本地求解库
    GitHub: https://github.com/
    PyPI: https://pypi.org/project/gtlv/
    """
    global slide_badtime
    
    async def _solve():
        client = Client()
        try:
            result = await client.solve(gt, challenge)
            return result.validate if hasattr(result, 'validate') else ""
        except Exception as e:
            print(f"gtlv 验证失败: {e}")
            return ""
    
    max_retry = 3
    for i in range(max_retry):
        try:
            validate = asyncio.run(_solve())
            if validate:
                print(f"滑块验证成功 (gtlv 模式)，第 {i+1} 次尝试")
                return validate
        except Exception as e:
            print(f"gtlv 验证异常，第 {i+1} 次尝试: {e}")
        slide_badtime += 1
        time.sleep(random.randint(1, 2))
    
    print(f"滑块验证失败，已尝试 {max_retry} 次")
    return ""


def slide_with_ddddocr(gt, challenge):
    """使用 ddddocr + 自定义轨迹进行滑块验证
    
    使用 ddddocr 进行缺口识别，配合自定义轨迹生成
    """
    global slide_badtime
    
    try:
        # 获取滑块验证码数据
        ts = int(time.time() * 1000)
        url = f"https://api.geetest.com/get.php?gt={gt}&challenge={challenge}&lang=zh-cn&pt=0&client_type=web&callback=geetest_{ts}"
        res = sessionGet.get(url)
        match = re.search(r'geetest_\d+\((.*)\)', res.text, re.DOTALL)
        data = json.loads(match.group(1))
        print("滑块初始化:", json.dumps(data, indent=2, ensure_ascii=False))
        
        # 获取滑块验证码图片
        ts = int(time.time() * 1000)
        url = f"https://api.geevisit.com/ajax.php?gt={gt}&challenge={challenge}&lang=zh-cn&pt=0&client_type=web&callback=geetest_{ts}"
        res = sessionGet.get(url)
        match = re.search(r'geetest_\d+\((.*)\)', res.text, re.DOTALL)
        data = json.loads(match.group(1))
        print("滑块数据:", json.dumps(data, indent=2, ensure_ascii=False))
        
        # 获取下一张验证码
        ts = int(time.time() * 1000)
        url = f"https://api.geevisit.com/get.php?is_next=true&type=slide&gt={gt}&challenge={challenge}&lang=zh-cn&https=false&protocol=https://&offline=false&product=embed&api_server=api.geetest.com&isPC=true&autoReset=true&width=100%25&callback=geetest_{ts}"
        res = sessionGet.get(url)
        match = re.search(r'geetest_\d+\((.*)\)', res.text, re.DOTALL)
        data = json.loads(match.group(1))
        print("滑块图片数据:", json.dumps(data, indent=2, ensure_ascii=False))
        
        if "data" not in data:
            print("获取滑块图片数据失败")
            return ""
        
        pic_data = data["data"]
        c = pic_data.get('c', [])
        s = pic_data.get('s', '')
        
        # 背景图和滑块图
        bg_url = 'https://static.geetest.com' + pic_data.get('bg', '')
        slice_url = 'https://static.geetest.com' + pic_data.get('slice', '')
        
        print(f"背景图: {bg_url}")
        print(f"滑块图: {slice_url}")
        
        # 下载图片
        bg_res = sessionGet.get(bg_url)
        slice_res = sessionGet.get(slice_url)
        
        # 使用 ddddocr 识别缺口位置
        result = slide_det.slide_match(slice_res.content, bg_res.content, simple_target=True)
        print(f"ddddocr 识别结果: {result}")
        
        # result 格式: [x, y] 或 {"target_y": y, "target": x}
        if isinstance(result, dict):
            distance = result.get('target', 0)
        elif isinstance(result, list) and len(result) >= 1:
            distance = result[0]
        else:
            distance = 0
        
        print(f"缺口距离: {distance}px")
        
        # 调整距离（极验滑块图有偏移）
        # 背景图通常是 260x160 或类似尺寸，需要根据实际情况调整
        distance = int(distance * 1.0)  # 缩放系数可能需要调整
        
        # 使用 gtlv 风格的验证
        validate = do_slide_verify(distance, bg_url, slice_url, gt, challenge, c, s)
        return validate
        
    except Exception as e:
        print(f"滑块验证异常: {e}")
        import traceback
        traceback.print_exc()
        return ""


def do_slide_verify(distance, bg_url, slice_url, gt, challenge, c, s):
    """执行滑块验证提交"""
    global slide_badtime
    
    try:
        # 生成滑块轨迹数据
        tracks = generate_slide_track(distance)
        passtime = tracks[-1][2]
        
        print(f"滑动距离: {distance}, 轨迹点数: {len(tracks)}, 耗时: {passtime}ms")
        
        # 使用 slide_w.js 生成辅助数据
        js_path = os.path.join(current_dir, 'slide_w.js')
        with open(js_path, 'r', encoding='utf-8') as f:
            js_content = f.read()
        
        track_data = execjs.compile(js_content).call(
            'get_slide_w_simple',
            distance, gt, challenge
        )
        track_info = json.loads(track_data)
        
        # 注意：极验 V3 滑块的 w 参数生成较为复杂
        # 这里使用简化版本，实际使用建议安装 gtlv 库获得更高准确率
        # 构造 userresponse
        userresponse = f"{distance}_{passtime}"
        
        # 提交验证
        time.sleep(1.5)
        ts = int(time.time() * 1000)
        
        # 构造 w 参数（简化版，可能需要根据实际情况调整）
        # 实际的 w 参数需要 AES + RSA 加密
        # 这里使用 base64 编码的 JSON 数据作为示例
        import base64
        
        ep_data = {
            "v": "6.0.9",
            "me": "0",
            "lp": "false",
            "la": "false",
            "mm": "false",
            "fi": "false",
            "mu": "false",
            "co": "false",
            "cy": "false",
            "sc": "false",
            "sd": "false",
            "se": "false",
            "si": "false",
            "su": "false",
            "ec": "0",
            "ts": int(time.time() * 1000),
            "sim": "0",
            "vid": "",
            "ct": int(time.time() * 1000)
        }
        
        w_data = {
            "userresponse": userresponse,
            "pt": 1,
            "lang": "zh-cn",
            "imgload": random.randint(100, 500),
            "passtime": passtime,
            "a": json.dumps(tracks),
            "ep": json.dumps(ep_data),
            "tm": int(time.time() * 1000)
        }
        
        w = base64.b64encode(json.dumps(w_data).encode()).decode()
        
        print(f"提交验证，w 参数长度: {len(w)}")
        
        url = f"https://api.geevisit.com/ajax.php?gt={gt}&challenge={challenge}&lang=zh-cn&pt=0&client_type=web&w={w}&callback=geetest_{ts}"
        res = sessionGet.get(url)
        match = re.search(r'geetest_\d+\((.*)\)', res.text, re.DOTALL)
        
        if match:
            result_data = json.loads(match.group(1))
            print("滑块验证返回:", json.dumps(result_data, indent=2, ensure_ascii=False))
            
            if result_data.get("data", {}).get("result") != "fail":
                validate = result_data["data"].get("validate", "")
                print(f"滑块验证成功! validate: {validate}")
                return validate
            else:
                print("滑块验证失败，结果为 fail")
                slide_badtime += 1
                if slide_badtime < 5:
                    time.sleep(random.randint(1, 2))
                    return slide_with_ddddocr(gt, challenge)
                return ""
        else:
            print(f"验证响应解析失败: {res.text[:200]}")
            return ""
            
    except Exception as e:
        print(f"滑块验证提交异常: {e}")
        import traceback
        traceback.print_exc()
        return ""


def generate_slide_track(distance):
    """生成滑块移动轨迹
    
    模拟人类滑动行为：先加速后减速，末尾有微调
    """
    tracks = []
    x = 0
    y = 0
    t = 0
    
    # 加速阶段 (前70%距离)
    mid = int(distance * 0.7)
    v = 0
    a1 = 0.15 + random.random() * 0.05
    
    while x < mid:
        t += random.randint(5, 15)
        v += a1
        x += v
        if x > mid:
            x = mid
        y += random.randint(-1, 1)
        y = max(-5, min(5, y))
        tracks.append([int(x), y, t])
    
    # 减速阶段 (后30%距离)
    a2 = -(0.1 + random.random() * 0.05)
    while x < distance:
        t += random.randint(5, 15)
        v += a2
        if v < 0.5:
            v = 0.5
        x += v
        if x > distance:
            x = distance
        y += random.randint(-1, 1)
        y = max(-5, min(5, y))
        tracks.append([int(x), y, t])
    
    # 末尾微调（人类滑动的细微抖动）
    for _ in range(random.randint(3, 8)):
        t += random.randint(10, 30)
        adj_x = distance + random.randint(-2, 2)
        adj_y = y + random.randint(-1, 1)
        tracks.append([adj_x, adj_y, t])
    
    return tracks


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
            "slide": "available" if (gtlv_available or slide_det is not None) else "unavailable",
            "slide_mode": "gtlv" if gtlv_available else ("ddddocr" if slide_det is not None else "none"),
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
        print(f"滑块(slide): 已启用 (gtlv 模式)")
    else:
        print(f"文字点选(click/fullpage/word): 未启用 (请安装 gtlv)")
        if slide_det is not None:
            print(f"滑块(slide): 已启用 (ddddocr 模式，建议安装 gtlv 提高准确率)")
        else:
            print(f"滑块(slide): 未启用 (请安装 ddddocr 或 gtlv)")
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
    
    app.run(host='0.0.0.0', port=8001)
