# GeetestMYS - 米游社极验验证码服务

本项目是一个专门针对米游社（Geetest 极验）验证码的验证及求解服务。支持**九宫格点选**、**滑块拼图**和**连线(match/multilink)** 三种验证码类型，通过 ONNX 神经网络和开源识别库进行本地化图像识别，并结合 JS 生成极验轨迹与校验参数 `w`，提供高效的 API 接口来完成自动化验证流程。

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
├── slide_w.js            # 滑块验证码轨迹生成辅助 JS
├── requirements.txt      # Python 依赖清单
├── server.py             # Flask Web 服务入口（支持九宫格/滑块/连线三种验证码）
└── README.md             # 本说明文档
```

---

## 🚀 环境准备与安装

### 1. 安装 Node.js
为保证 `PyExecJS` 能够正常执行复杂的 JS 轨迹计算，您的系统中必须安装 **Node.js**（推荐 16.x 或以上版本）。

### 2. 安装基础 Python 依赖
```bash
pip install -r requirements.txt
```

### 3. 安装滑块验证码支持（可选）

**方案 A：使用 gtlv（推荐，准确率高）**

gtlv 是极验 V3 点选与滑动验证码的 Python 本地求解库，Rust 核心实现，准确率高。

[$TRAE_REF](https://pypi.org/project/gtlv/)

```bash
pip install gtlv
```

> **要求**：Python 3.10+

**方案 B：使用 ddddocr（轻量级）**

ddddocr 是通用验证码识别 OCR 库，支持滑块缺口识别。

[$TRAE_REF](https://pypi.org/project/ddddocr/)

```bash
pip install ddddocr
```

> **注意**：ddddocr 模式仅做缺口识别，w 参数生成为简化版本，准确率可能不如 gtlv。

### 4. 安装连线(multilink)验证码支持（可选）

连线验证码（match）是极验 V4 的验证码类型，使用 `wulu-geetest-bypass` 库实现。

[$TRAE_REF](https://github.com/wulu007/geetest-bypass)

```bash
pip install "wulu-geetest-bypass[all]"
```

> **要求**：Python 3.11+
> 
> **注意**：连线(match/multilink)是极验 V4 的类型，使用 `captcha_id` 而非 `gt+challenge`。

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
九宫格(nine): 已启用
滑块(slide): 已启用 (gtlv 模式)
连线(match/multilink): 已启用 (wulu-geetest-bypass V4)
============================================================
API 接口:
  GET /nine?gt=xxx&challenge=xxx     - 九宫格验证码
  GET /slide?gt=xxx&challenge=xxx    - 滑块验证码
  GET /match?captcha_id=xxx           - 连线验证码(V4)
  GET /multilink?captcha_id=xxx       - 连线验证码(V4, 别名)
  GET /verify?type=xxx&...            - 统一接口
  GET /health                          - 健康检查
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
    "slide": "available",
    "slide_mode": "gtlv",
    "match/multilink": "available"
  }
}
```

### 3. API 调用说明

#### 3.1 九宫格验证码（原有功能）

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

#### 3.2 滑块验证码（新增）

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
    "gt": "f1ef97c0f16f3938cf38a0a86f78bc0f",
    "challenge": "5c1b6973e6a0d0d8291fbc5cb54f15d2",
    "validate": "xxx..."
  }
}
```

> **说明**：
> - 如果安装了 `gtlv`，自动使用 gtlv 模式（推荐，准确率高）
> - 如果仅安装了 `ddddocr`，使用 ddddocr 模式（缺口识别 + 简化 w 参数）
> - 如果都没安装，返回错误提示

---

#### 3.3 连线(multilink/match)验证码（新增）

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

#### 3.4 统一接口

- **请求路径**：`/verify`
- **请求方法**：`GET`
- **请求参数**：
  
  | 参数名 | 类型 | 必填 | 描述 |
  | :--- | :--- | :--- | :--- |
  | `type` | string | 是 | 验证码类型：`nine` / `slide` / `match` / `multilink` |
  | `gt` | string | 否 | V3 gt 参数（nine/slide 需要） |
  | `challenge` | string | 否 | V3 challenge 参数（nine/slide 需要） |
  | `captcha_id` | string | 否 | V4 captcha_id（match/multilink 需要） |

**请求示例**：
```http
http://127.0.0.1:8001/verify?type=slide&gt=xxx&challenge=xxx
http://127.0.0.1:8001/verify?type=match&captcha_id=xxx
```

---

## 📦 集成的开源项目

本项目整合了以下优秀的开源验证码解决方案：

| 项目 | 用途 | 来源 |
|---|---|---|
| **gtlv** | 极验 V3 滑块完整求解（推荐） | [PyPI](https://pypi.org/project/gtlv/) |
| **ddddocr** | 通用滑块缺口识别 | [PyPI](https://pypi.org/project/ddddocr/) / [Gitee](https://gitee.com/bctos_cn/ddddocr) |
| **wulu-geetest-bypass** | 极验 V4 多类型验证码（连线/滑块/五子棋等） | [GitHub](https://github.com/wulu007/geetest-bypass) / [PyPI](https://pypi.org/project/wulu-geetest-bypass/) |

---

## 🔧 常见问题

### Q1: 滑块验证准确率不高怎么办？
A: 推荐安装 `gtlv` 库，它使用 Rust 核心实现了完整的滑块求解（乱序背景还原 + 缺口定位 + 轨迹生成 + w 参数加密），准确率远高于简化版的 ddddocr 模式。

```bash
pip install gtlv
```

### Q2: 连线(multilink)验证需要 gt+challenge 吗？
A: 不需要。连线验证码是极验 V4 的类型，使用 `captcha_id` 参数。极验 V3 使用 `gt+challenge`，V4 使用 `captcha_id`，两者不一样。

### Q3: 米游社用的是 V3 还是 V4？
A: 米游社（MYS）主要使用极验 V3 的九宫格点击验证码。滑块验证码在 V3 中也存在。连线(match)验证码主要出现在 V4 站点。

### Q4: 如何确定验证码类型？
A: 可以根据网站使用的 JS 文件判断：
- V3: 加载 `gt.js` 或 `geetest.xxx.js`，使用 `initGeetest`
- V4: 加载 `gt4.js`，使用 `initGeetest4`

---

## 📄 License

本项目仅供学习研究使用。整合的各开源项目遵循其各自的开源协议。
