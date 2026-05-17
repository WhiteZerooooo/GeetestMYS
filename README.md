# GeetestMYS - 米游社极验验证码服务

本项目是一个专门针对米游社（Geetest 极验）九宫格点选/识别验证码的验证及求解服务。通过 ONNX 神经网络进行本地化图像识别，并结合 `main.js` 生成极验轨迹与校验参数 `w`，提供高效的 API 接口来完成自动化验证流程。

---

## ⚠️ 免责声明

> [!IMPORTANT]
> **本项目仅供学术交流与学习研究使用，严禁用于任何商业、破坏、恶意自动化攻击等非法用途。**
> - 本项目所涉及的技术、代码及模型，仅用于探讨图像识别及反爬虫安全机制，请勿在生产环境或未授权的环境中使用。
> - 使用本项目产生的任何后果与损失，均由使用者本人承担，作者不承担任何法律责任。

---

## 🛠️ 项目结构

经过重构与优化，项目结构已精简至核心文件，移除了对本地临时磁盘缓存目录的依赖，改用**全内存处理**，从而大幅提升了处理速度和系统健壮性：

```text
GeetestMYS/
├── model/
│   └── resnet18.onnx     # 用于点选图片相似度推理的 ResNet-18 神经网络模型
├── main.js               # 极验 w 参数生成与轨迹模拟核心 JS 逻辑
├── requirements.txt      # Python 依赖清单
├── server.py             # Flask Web 服务入口（已集成纯内存图片裁剪与识别）
└── README.md             # 本说明文档
```

---

## 🚀 环境准备与安装

在使用本项目之前，需要准备 Python 运行环境以及 JavaScript 执行引擎（因为项目使用了 `PyExecJS` 库来调用 `main.js` 计算轨迹）。

### 1. 安装 Node.js
为保证 `PyExecJS` 能够正常执行复杂的 JS 轨迹计算，您的系统中必须安装 **Node.js**（推荐 16.x 或以上版本）。
- Windows 用户可前往 [Node.js 官网](https://nodejs.org/) 下载安装包进行安装。
- 安装完成后，请打开命令行输入以下命令以验证是否安装成功：
  ```bash
  node -v
  ```

### 2. 安装 Python 依赖
在项目根目录下打开终端，执行以下命令安装运行所需的 Python 三方库：
```bash
pip install -r requirements.txt
```

> [!TIP]
> 建议在虚拟环境（Venv 或 Conda）中运行，以避免包版本冲突。

---

## 💻 使用方法与运行

### 1. 启动 Flask 服务
直接运行主程序 `server.py`：
```bash
python server.py
```
启动成功后，Flask 会在本地的 `8001` 端口上监听请求。终端中会输出模型加载的耗时提示，如：
```text
加载模型，耗时: 1.234s
 * Running on all addresses (0.0.0.0)
 * Running on http://127.0.0.1:8001
```

### 2. API 调用说明

服务提供了一个 GET 类型的求解接口，您只需要传入极验验证码初始时获取的 `gt` 和 `challenge` 即可。

#### 接口信息
- **请求路径**：`/nine`
- **请求方法**：`GET`
- **请求参数**：
  
  | 参数名 | 类型 | 必填 | 描述 |
  | :--- | :--- | :--- | :--- |
  | `gt` | string | 是 | 米游社极验验证码的 gt 参数 |
  | `challenge` | string | 是 | 米游社极验验证码的 challenge 参数 |

#### 请求示例
```http
http://127.0.0.1:8001/nine?gt=f1ef97c0f16f3938cf38a0a86f78bc0f&challenge=5c1b6973e6a0d0d8291fbc5cb54f15d2
```

#### 响应示例（成功）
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

> [!NOTE]
> 如果验证通过，返回的 `validate` 即可用于后续的登录或数据提交请求；如果验证失败，接口将在内部重试（上限 10 次），若一直失败则返回空字符串。
