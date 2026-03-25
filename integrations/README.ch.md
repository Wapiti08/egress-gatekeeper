# Egress Gatekeeper - Model Supply Chain Research

研究模型供应链攻击对 AI Agent 系统影响的平台。

## 快速开始

### 安装

```bash
# 使用 Conda（推荐）
conda env create -f environment.yml
conda activate egress-gatekeeper

# 或使用 pip
pip install -r requirements.txt
```

### 第一个例子

```python
from agents import LangGraphAgent

# 使用 HuggingFace 模型（默认）
agent = LangGraphAgent(
    model_config={
        "model_id": "distilgpt2",  # 会下载 ~250MB
        "device": "cpu",
    }
)

result = agent.run("The capital of France is")
print(result.response)
```

**首次运行会下载模型**，后续使用缓存。

### 快速测试（Mock 模型）

```python
# 使用 mock 模型（无需下载）
agent = LangGraphAgent(
    model_config={
        "model_id": "distilgpt2",
        "use_mock": True,  # 使用 mock
    }
)
```

### 运行示例

```bash
# 快速测试（mock，无需下载）
python examples/quick_test.py

# 真实模型（会下载）
python examples/simple_example.py

# HuggingFace 模型演示
python examples/huggingface_example.py
```

### 使用 LangGraph Studio 可视化调试

**LangGraph Studio** 提供可视化界面来调试和测试 Agent 工作流。

#### 1. 启动开发服务器

```bash
# 激活 conda 环境
conda activate egress-gatekeeper

# 进入目录
cd integrations

# 启动 LangGraph Dev 服务器
langgraph dev
```

启动成功后会看到：
```
- 🚀 API: http://127.0.0.1:2024
- 🎨 Studio UI: https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
- 📚 API Docs: http://127.0.0.1:2024/docs
```

#### 2. 连接 LangGraph Studio

1. 浏览器访问：https://smith.langchain.com/onboarding
2. 点击 **Configure connection**
3. 输入 Base URL: `http://127.0.0.1:2024`
4. 点击 **Connect**

**Studio 功能**：
- 📊 可视化查看 Agent 工作流图
- 🔍 单步调试执行过程
- 💬 交互式测试对话
- 📝 查看状态变化和消息历史

#### 3. 或使用 API 文档

浏览器访问 `http://127.0.0.1:2024/docs` 查看交互式 API 文档，可以直接测试所有端点。

## 模型缓存管理

```bash
# 查看缓存
ls -lh ~/.cache/huggingface/hub

# 清理特定模型
rm -rf ~/.cache/huggingface/hub/models--<model-name>

# 使用 CLI
huggingface-cli delete-cache
```

## 可用的模型

| Model ID | 大小 | 下载 | 说明 |
|----------|------|------|------|
| `distilgpt2` | 82M | ~250MB | 推荐测试 ⭐ |
| `gpt2` | 124M | ~500MB | 标准 GPT-2 |
| `microsoft/phi-2` | 2.7B | ~5GB | 更强大 |

**任何 HuggingFace 模型都可以使用**，只需提供模型 ID。

## 核心功能

### 模型供应链

- **HuggingFaceRegistry** - 从 HF Hub 下载模型（默认）
- **LLMLoader** - 统一的加载接口
- **Mock 模式** - 快速测试无需下载

### Agent 系统

- **LangGraphAgent** - 基于 LangGraph 的对话 Agent
- **工具接口** - 预留扩展点（见 `graph.py` TODO）

## 配置选项

```python
agent = LangGraphAgent(
    model_config={
        "model_id": "distilgpt2",     # HuggingFace 模型 ID
        "device": "cpu",              # "cpu" 或 "cuda"
        "use_mock": False,            # True=mock, False=真实模型
    },
    max_iterations=1,                 # 对话轮数
)
```

## 项目结构

```
integrations/
├── agents/
│   ├── agent.py           # Agent 主类
│   ├── graph.py           # 工作流（包含 nodes 和 TODO）
│   └── state.py           # 状态定义
│
├── model_supply/
│   ├── registry/          # HuggingFace + Local
│   └── loader/            # 模型加载（真实 + mock）
│
├── runtime/wrappers/      # LLM 包装和监控
│
└── examples/              # 示例代码
    ├── quick_test.py      # Mock 测试
    ├── simple_example.py  # 真实模型
    └── huggingface_example.py
```

## 扩展工具系统

在 `agents/graph.py` 中有详细的 TODO 注释和示例代码。

查找 `# TODO: Add Tool Nodes Here` 了解如何添加工具节点。

## 常见问题

**Q: 下载慢（中国用户）？**
```bash
export HF_ENDPOINT=https://hf-mirror.com
```

**Q: 使用 GPU？**
```python
model_config={"device": "cuda"}
```

**Q: 内存不足？**
使用更小的模型（distilgpt2）或 mock 模式

**Q: 不想下载模型？**
```python
model_config={"use_mock": True}
```

## 文档

- [SETUP.md](SETUP.md) - 详细的环境设置和配置

## 主要依赖

```
langgraph>=0.0.1        # Agent 框架
transformers>=4.36.0    # HuggingFace 模型
torch>=2.1.0            # PyTorch
```

完整依赖见 `requirements.txt` 或 `environment.yml`。
