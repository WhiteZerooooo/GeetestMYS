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
print("加载模型，耗时:", time.time() - start)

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

def Geetest(gt, challenge, c = [], s = "", isRe = False):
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

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8001)
