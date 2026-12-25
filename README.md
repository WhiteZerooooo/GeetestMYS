# GeetestMYS - 米游社极验验证码服务

本项目是一个专门针对米游社（Geetest 极验）验证码的验证及求解服务。支持**九宫格点选**、**文字点选（fullpage/word）**、**滑块拼图**和**连线(match/multilink)** 等多种验证码类型，通过 ONNX 神经网络和开源识别库进行本地化图像识别，并结合 JS 生成极验轨迹与校验参数 `w`，提供高效的 API 接口来完成自动化验证流程。

---

## ⚠️ 免责声明

> [!IMPORTANT]
> **本项目仅供学术交流与学习研究使用，严禁用于任何商业、破坏、恶意自动化攻击等非法用途。**
> - 本项目所涉及的技术、代码及模型，仅用于探讨图像识别及反爬虫安全机制，请勿在生产环境或未授权的环境中使用。
> - 使用本项目产生的任何后果与损失，均由使用者本人承担，作者不承担任何法律责任。

---

## 🛠️ 项目结构

```text
GeetestMYS/
├── model/
│   └── resnet18.onnx     # 九宫格点选图片相似度推理的 ResNet-18 神经网络模型
├── main.js               # 极验 V3 九宫格 w 参数生成与轨迹模拟核心 JS 逻辑
├── playwright_slide.py   # 极验 V6 滑块求解器（Playwright 浏览器方案）
├── requirements.txt      # Python 依赖清单
├── server.py             # Flask Web 服务入口（支持九宫格/文字点选/滑块/连线）
└── README.md             # 本说明文档
```

---

## 🚀 环境准备与安装

### 1. 安装 Node.js
为保证 `PyExecJS` 能够正常执行复杂的 JS 轨迹计算，您的系统中必须安装 **Node.js**（推荐 16.x 或以上版本）。

### 2. 安装全部依赖
```bash
pip install -r requirements.txt
```

> **requirements.txt 已包含核心依赖**：Flask、ONNX（九宫格）、gtlv（文字点选）、playwright（V6 滑块）。V4 连线依赖较重，按需手动安装。

### 3. 依赖说明

| 依赖 | 用途 | 必选 |
|---|---|---|
| Flask + onnxruntime | 九宫格验证码 | ✅ |
| **gtlv** | 文字点选(fullpage/word)，Rust 核心，准确率高 | ✅ |
| **playwright** | V6 滑块(multilink) 浏览器方案，由浏览器生成 w 参数 | ✅ |
| wulu-geetest-bypass[all] | 极验 V4 连线(match/multilink)，未安装则相关接口返回提示 | ⬜ 可选 |

> 滑块还需要浏览器：`playwright install chromium`，或直接复用系统 Chrome（程序会自动探测 Chrome 路径）。

---

## 💻 使用方法与运行

### 1. 启动 Flask 服务
直接运行主程序 `server.py`：
```bash
python server.py
```

启动成功后，终端会输出各模块的启用状态：
```text
============================================================
GeetestMYS - 极验验证码服务
============================================================
九宫格(nine): 已启用 (ONNX ResNet18)
文字点选(click/fullpage/word): 已启用 (gtlv YOLO+特征匹配)
滑块(slide): 已启用 (playwright V6 浏览器方案)
连线(match/multilink): 未启用 (请安装 wulu-geetest-bypass[all])
============================================================
API 接口:
  GET /nine?gt=xxx&challenge=xxx        - 九宫格验证码
  GET /click?gt=xxx&challenge=xxx       - 文字点选(fullpage/word)
  GET /fullpage?gt=xxx&challenge=xxx    - 文字点选(别名)
  GET /word?gt=xxx&challenge=xxx        - 文字点选(别名)
  GET /slide?gt=xxx&challenge=xxx       - 滑块验证码
  GET /auto?gt=xxx&challenge=xxx        - 自动判型(click/slide)
  GET /match?captcha_id=xxx              - 连线验证码(V4)
  GET /multilink?captcha_id=xxx          - 连线验证码(V4, 别名)
  GET /verify?type=xxx&...               - 统一接口
  GET /health                             - 健康检查
============================================================
```

### 2. 健康检查
```http
GET /health
```

响应示例：
```json
{
  "status": "ok",
  "modules": {
    "nine": "available",
    "gtlv (click+slide)": "available",
    "click/fullpage/word": "available",
    "slide": "available",
    "slide_mode": "gtlv",
    "match/multilink (V4)": "available"
  }
}
```

---

## 📡 API 接口说明

### 3.1 九宫格验证码（nine）

- **请求路径**：`/nine`
- **请求方法**：`GET`
- **请求参数**：
  
  | 参数名 | 类型 | 必填 | 描述 |
  | :--- | :--- | :--- | :--- |
  | `gt` | string | 是 | 极验验证码的 gt 参数 |
  | `challenge` | string | 是 | 极验验证码的 challenge 参数 |

**请求示例**：
```http
http://127.0.0.1:8001/nine?gt=f1ef97c0f16f3938cf38a0a86f78bc0f&challenge=5c1b6973e6a0d0d8291fbc5cb54f15d2
```

**响应示例（成功）**：
```json
{
  "msg": "",
  "data": {
    "gt": "f1ef97c0f16f3938cf38a0a86f78bc0f",
    "challenge": "5c1b6973e6a0d0d8291fbc5cb54f15d2",
    "validate": "e89d1b017f8d689efb36e890c23ea5bd"
  }
}
```

---

### 3.2 文字点选验证码（click/fullpage/word）⭐ 新增

> 基于 **gtlv** 实现，使用 YOLO 检测 + Siamese 特征匹配，准确率高。
> 支持的别名：`/click`、`/fullpage`、`/word`

- **请求路径**：`/click` 或 `/fullpage` 或 `/word`
- **请求方法**：`GET`
- **请求参数**：
  
  | 参数名 | 类型 | 必填 | 描述 |
  | :--- | :--- | :--- | :--- |
  | `gt` | string | 是 | 极验 V3 gt 参数 |
  | `challenge` | string | 是 | 极验 V3 challenge 参数 |

**请求示例**：
```http
http://127.0.0.1:8001/click?gt=f1ef97c0f16f3938cf38a0a86f78bc0f&challenge=5c1b6973e6a0d0d8291fbc5cb54f15d2
http://127.0.0.1:8001/fullpage?gt=f1ef97c0f16f3938cf38a0a86f78bc0f&challenge=5c1b6973e6a0d0d8291fbc5cb54f15d2
```

**响应示例（成功）**：
```json
{
  "msg": "",
  "data": {
    "gt": "f1ef97c0f16f3938cf38a0a86f78bc0f",
    "challenge": "5c1b6973e6a0d0d8291fbc5cb54f15d2",
    "validate": "xxx...",
    "captcha_type": "click"
  }
}
```

> **说明**：
> - 使用 gtlv 的 YOLO 检测 + 特征匹配算法识别文字点选验证码
> - 自动根据提示框宽高比确定提示字数，以矩形最优指派跳过干扰字
> - 自动重试最多 3 次

---

### 3.3 自动判型接口（auto/gtlv）

> 不知道是什么类型？用这个接口自动判断！
> 先通过 `ajax.php` 非破坏性探测真实类型（不消耗 challenge），再分发到对应求解器：滑块走 Playwright，文字点选走 gtlv。

- **请求路径**：`/auto` 或 `/gtlv`
- **请求方法**：`GET`
- **请求参数**：
  
  | 参数名 | 类型 | 必填 | 描述 |
  | :--- | :--- | :--- | :--- |
  | `gt` | string | 是 | 极验 V3 gt 参数 |
  | `challenge` | string | 是 | 极验 V3 challenge 参数 |

**请求示例**：
```http
http://127.0.0.1:8001/auto?gt=f1ef97c0f16f3938cf38a0a86f78bc0f&challenge=5c1b6973e6a0d0d8291fbc5cb54f15d2
```

**响应示例（成功）**：
```json
{
  "msg": "",
  "data": {
    "gt": "f1ef97c0f16f3938cf38a0a86f78bc0f",
    "challenge": "5c1b6973e6a0d0d8291fbc5cb54f15d2",
    "validate": "xxx...",
    "captcha_type": "click"
  }
}
```

> **captcha_type 字段**：返回 `"click"` 表示是文字点选，返回 `"slide"` 表示是滑块。

---

### 3.4 滑块验证码（slide）

- **请求路径**：`/slide`
- **请求方法**：`GET`
- **请求参数**：
  
  | 参数名 | 类型 | 必填 | 描述 |
  | :--- | :--- | :--- | :--- |
  | `gt` | string | 是 | 极验验证码的 gt 参数 |
  | `challenge` | string | 是 | 极验验证码的 challenge 参数 |

**请求示例**：
```http
http://127.0.0.1:8001/slide?gt=f1ef97c0f16f3938cf38a0a86f78bc0f&challenge=5c1b6973e6a0d0d8291fbc5cb54f15d2
```

**响应示例（成功）**：
```json
{
  "msg": "",
  "data": {
    "gt": "d019a22590a54475b8e30eeb2854aab9",
    "challenge": "2b935ee5f69d2e53678ef7a02de071a4kv",
    "validate": "bbfa8dc624ec325c85dc7861b329855e",
    "seccode": "bbfa8dc624ec325c85dc7861b329855e|jordan",
    "captcha_type": "slide",
    "stage": "verify",
    "error": "",
    "challenge_expired": false,
    "solver": "playwright",
    "distance": 144
  }
}
```

> **说明**：
> - 使用 Playwright 加载极验官方 JS，由浏览器自己生成 w 参数，无需逆向协议
> - 缺口位置通过 canvas 像素差直接计算，不依赖 OCR
> - 单个 challenge 只能验证一次，失败后 `challenge_expired` 为 `true`，需重新获取
> - 常见失败 `stage`：`captcha_error`（challenge 失效/old challenge）、`no_slider`（非滑块类型）、`verify_failed`（轨迹或缺口偏差）

---

### 3.5 连线(multilink/match)验证码

> **重要**：连线验证码是极验 **V4** 的类型，使用 `captcha_id` 而非 `gt+challenge`。

- **请求路径**：`/match` 或 `/multilink`
- **请求方法**：`GET`
- **请求参数**：
  
  | 参数名 | 类型 | 必填 | 描述 |
  | :--- | :--- | :--- | :--- |
  | `captcha_id` | string | 是 | 极验 V4 captcha_id |
  | `risk_type` | string | 否 | 验证类型，默认 `match`（连线） |

**支持的 risk_type**：
| 类型 | 描述 |
|---|---|
| `ai` | 静默验证 |
| `slide` | 滑块拼图 |
| `match` | 3×3 连线（即 multilink）⭐ |
| `winlinze` | 五子棋 |
| `svg_seed` | SVG 3x3 图片选择 |
| `svg_icon` | SVG 2x2 图标选择 |
| `voice` | 语音验证 |

**请求示例**：
```http
http://127.0.0.1:8001/match?captcha_id=e392e1d7fd421dc63325744d5a2b9c73
```

**响应示例（成功）**：
```json
{
  "msg": "",
  "data": {
    "captcha_id": "e392e1d7fd421dc63325744d5a2b9c73",
    "lot_number": "xxx...",
    "pass_token": "xxx...",
    "gen_time": "xxx...",
    "captcha_output": "xxx..."
  }
}
```

---

### 3.6 统一接口

- **请求路径**：`/verify`
- **请求方法**：`GET`
- **请求参数**：
  
  | 参数名 | 类型 | 必填 | 描述 |
  | :--- | :--- | :--- | :--- |
  | `type` | string | 是 | 验证码类型，见下方说明 |
  | `gt` | string | 否 | V3 gt 参数（nine/slide/click/auto 需要） |
  | `challenge` | string | 否 | V3 challenge 参数（nine/slide/click/auto 需要） |
  | `captcha_id` | string | 否 | V4 captcha_id（match/multilink 需要） |

**type 可选值**：

| type 值 | 验证码类型 | 版本 | 参数 |
|---|---|---|---|
| `nine` | 九宫格点选 | V3 | gt + challenge |
| `click` / `fullpage` / `word` | 文字点选 | V3 | gt + challenge |
| `slide` | 滑块拼图 | V3 | gt + challenge |
| `auto` / `gtlv` | 自动判型（click/slide） | V3 | gt + challenge |
| `match` / `multilink` | 连线 | V4 | captcha_id |

**请求示例**：
```http
http://127.0.0.1:8001/verify?type=nine&gt=xxx&challenge=xxx
http://127.0.0.1:8001/verify?type=click&gt=xxx&challenge=xxx
http://127.0.0.1:8001/verify?type=slide&gt=xxx&challenge=xxx
http://127.0.0.1:8001/verify?type=auto&gt=xxx&challenge=xxx
http://127.0.0.1:8001/verify?type=match&captcha_id=xxx
```

---

## 📦 集成的开源项目

本项目整合了以下优秀的开源验证码解决方案：

| 项目 | 支持的验证码类型 | 核心技术 | 来源 |
|---|---|---|---|
| **gtlv** | 文字点选(fullpage/word)，自动判型 | YOLO 检测 + Siamese 特征匹配 + Rust 核心 | [GitHub](https://github.com/cca2878/gtlv-py) / [PyPI](https://pypi.org/project/gtlv/) |
| **Playwright** | V6 滑块(multilink) | 浏览器执行官方 JS + canvas 像素差 | [playwright.dev](https://playwright.dev/python/) |
| **wulu-geetest-bypass**（可选） | V4 连线/滑块/五子棋/图标点选等 7 种 | 多求解器 + 轨迹模拟 | [GitHub](https://github.com/wulu007/geetest-bypass) / [PyPI](https://pypi.org/project/wulu-geetest-bypass/) |
| **自建 ONNX** | 九宫格点选 | ResNet18 特征相似度 | 本项目 |

---

## 📊 验证码类型对照表

| 类型名 | 别名 | 版本 | 实现方式 | 准确率 |
|---|---|---|---|---|
| 九宫格 | nine / 3x3 图标 | V3 | ResNet18 特征匹配 | 高 |
| 文字点选 | click / fullpage / word | V3 | gtlv (YOLO + 特征匹配) | 高 |
| 滑块 | slide / 拼图 | V6 (multilink) | Playwright 浏览器方案 | 高 |
| 自动判型 | auto / gtlv | V3 / V6 | 探测类型后分发到对应求解器 | - |
| 连线 | match / multilink | V4 | wulu-geetest-bypass（需手动安装） | - |

---

## 🔧 常见问题

### Q1: fullpage 和 word 有什么区别？
A: 本质上是同一种类型——**文字点选验证码**。不同场景叫法不同：
- `fullpage`：表示整页/全屏点选（大图模式）
- `word`：表示文字点选（按文字提示点击）
- `click`：极验官方类型名
- 本项目中 `/click`、`/fullpage`、`/word` 三个接口功能完全相同，都是调用 gtlv 的点选求解器。

### Q2: 滑块验证失败怎么办？
A: 先看返回里的 `stage` 和 `challenge_expired`：
- `challenge_expired: true`（常见 `captcha_error` / `old challenge`）：challenge 已被使用或过期，**重新获取 challenge** 即可，不是求解器问题；
- `verify_failed`：缺口定位或轨迹被判定异常，可重试一次新的 challenge；
- `no_slider`：这个 gt 当前不是滑块类型，用 `/auto` 先探测类型。

### Q3: 连线(multilink)验证需要 gt+challenge 吗？
A: 不需要。连线验证码是极验 V4 的类型，使用 `captcha_id` 参数。极验 V3 使用 `gt+challenge`，V4 使用 `captcha_id`，两者不一样。

### Q4: 米游社用的是 V3 还是 V4？
A: 米游社（MYS）主要使用极验 V3 的九宫格点击验证码。滑块和文字点选在 V3 中也存在。连线(match)验证码主要出现在 V4 站点。

### Q5: 如何确定验证码类型？
A: 可以根据网站使用的 JS 文件判断：
- V3: 加载 `gt.js` 或 `geetest.xxx.js`，使用 `initGeetest`
- V4: 加载 `gt4.js`，使用 `initGeetest4`

如果不确定 V3 是点选还是滑块，直接用 `/auto` 接口自动判型。

### Q6: gtlv 支持九宫格(nine)吗？
A: gtlv 的点选求解器是针对**文字点选**（fullpage/word）的，不支持九宫格。九宫格使用本项目自带的 ResNet18 ONNX 模型。

---

## 📄 License

本项目仅供学习研究使用。整合的各开源项目遵循其各自的开源协议。
