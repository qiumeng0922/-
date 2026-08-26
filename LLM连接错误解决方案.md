# LLM 连接错误解决方案

## 🔴 错误信息

```python
AttributeError: 'NoneType' object has no attribute 'chat'
```

**发生位置：** `integrated_service.py` 第309行

```python
response = llm_client.chat(...)  # llm_client 是 None
```

---

## 📊 错误原因分析

### 问题流程

```
1. 启动服务
   ↓
2. 执行 startup_event() 初始化 llm_client
   ↓
3. 尝试连接 127.0.0.1:5030 获取 appKey
   ↓
4. ❌ Connection refused (连接被拒绝)
   ↓
5. 抛出异常，但被 try-except 捕获
   ↓
6. ⚠️ llm_client 保持初始值 None
   ↓
7. 服务继续运行（但 llm_client = None）
   ↓
8. 收到请求时调用 llm_client.chat()
   ↓
9. 💥 报错：'NoneType' object has no attribute 'chat'
```

### 根本原因

**LLM 服务器（127.0.0.1:5030）不可用**

启动日志中的关键信息：
```
2025-11-24 13:26:39,597 - custom_llm_client - WARNING - 使用https协议获取appKey失败: 
HTTPSConnectionPool(host='127.0.0.1', port=5030): Max retries exceeded... 
Connection refused

2025-11-24 13:26:39,597 - custom_llm_client - ERROR - ❌ 所有协议都无法获取appKey
2025-11-24 13:26:39,597 - __main__ - ERROR - ❌ 启动失败: 无法连接到LLM服务器
```

---

## 🛠️ 解决方案

### ✅ 方案1：启动 LLM 服务器（推荐）

#### 检查服务状态

```bash
# 检查 5030 端口是否有服务
lsof -i :5030
netstat -an | grep 5030
```

#### 启动 LLM 服务

**如果您有本地 LLM 服务：**

```bash
# 示例：启动 llm_server
cd /path/to/llm_server
python3 llm_server.py
```

**如果使用远程 LLM 服务，请跳到方案2**

---

### ✅ 方案2：修改配置指向正确的 LLM 服务器

**步骤：**

1. 找到实际的 LLM 服务器地址（例如：`10.10.65.104:5030`）

2. 修改 `integrated_service.py` 第656行：

```python
# 原代码
llm_client = CustomLLMClient(
    base_url="https://127.0.0.1:5030",  # ❌ 本地服务不可用
    ...
)

# 修改为
llm_client = CustomLLMClient(
    base_url="https://10.10.65.104:5030",  # ✅ 实际的LLM服务器
    ...
)
```

3. 重启服务

```bash
# 停止当前服务（Ctrl+C）
# 重新启动
python3 integrated_service.py
```

---

### ✅ 方案3：添加防御性检查（临时方案）

**目的：** 在 llm_client 为 None 时给出更清晰的错误提示

**修改位置：** `integrated_service.py`

#### 修改1：场景1 - 谈话推荐（约第305行）

```python
# 在调用 llm_client.chat() 之前添加检查
def generate_summary_chat_mode(...):
    ...
    logger.info("="*80)
    
    # 🆕 添加检查
    if llm_client is None:
        logger.error("❌ LLM客户端未初始化，无法生成推荐记录")
        raise Exception("LLM服务不可用，请检查LLM服务器（127.0.0.1:5030）是否正常运行")
    
    # 调用大模型
    response = llm_client.chat(...)
```

#### 修改2：场景2 - 深入考察（约第404行）

同样添加检查：

```python
def generate_scene2_summary(...):
    ...
    # 🆕 添加检查
    if llm_client is None:
        logger.error("❌ LLM客户端未初始化")
        raise Exception("LLM服务不可用")
    
    response = llm_client.chat(...)
```

#### 修改3：场景3 - 延申考察（约第503行）
#### 修改4：场景4 - 人选面谈（约第602行）

在所有调用 `llm_client.chat()` 的地方添加类似检查。

---

## 🔍 验证解决方案

### 检查清单

#### ✅ 检查1：LLM 服务可用

```bash
# 测试连接
curl -k https://127.0.0.1:5030/knowledgeService/extSecret/generateAppKey \
  -H "Content-Type: application/json" \
  -d '{"appId":1001300033,"appSecret":"24e74daf74124b0b96c9cb113162a976"}'
```

**预期结果：** 返回 JSON 数据（包含 appKey）

**如果失败：** 说明 LLM 服务不可用，需要启动或修改配置

#### ✅ 检查2：启动日志

重启服务后，查看日志：

```bash
python3 integrated_service.py
```

**成功标志：**
```
✅ 成功获取appKey (使用https协议): a506e773...
✅ 自定义大模型客户端初始化成功
✅ 标签分析系统初始化成功
✅ 候选人匹配器初始化成功
✅ 服务启动成功
```

**失败标志：**
```
❌ 所有协议都无法获取appKey
❌ 启动失败: 无法连接到LLM服务器
```

#### ✅ 检查3：发送测试请求

```bash
curl -X POST http://127.0.0.1:5000/api/process \
  -H "Content-Type: application/json" \
  -d '{
    "name": "张三",
    "appointId": "test123",
    "planId": "plan123",
    "speakId": "speak123",
    "postLevel": 1,
    "content": [...]
  }'
```

**成功标志：** 返回正常的 JSON 响应，包含推荐记录和标签

**失败标志：** 报错 `'NoneType' object has no attribute 'chat'`

---

## 📌 常见问题

### Q1：为什么服务可以启动，但无法处理请求？

**A：** 因为 `startup_event()` 中的 `try-except` 捕获了异常，但没有 `raise`，所以服务继续启动。但 `llm_client` 仍是 `None`。

### Q2：如何彻底解决这个问题？

**A：** 确保 LLM 服务器可用，有两个选择：
1. 启动本地 LLM 服务（127.0.0.1:5030）
2. 修改配置指向远程 LLM 服务（如 10.10.65.104:5030）

### Q3：可以不使用 LLM 吗？

**A：** 不可以。这个系统的核心功能（生成推荐记录、标签去重）都依赖 LLM。

### Q4：为什么配置的是 127.0.0.1，实际应该用哪个地址？

**A：** 从之前的日志看，实际可用的 LLM 服务器是 `10.10.65.104:5030`。

**建议修改：**
```python
base_url="https://10.10.65.104:5030",  # 使用实际可用的服务器
```

---

## 🎯 推荐解决步骤

### 快速修复（推荐）

```bash
# 1. 停止当前服务
# 按 Ctrl+C

# 2. 修改配置
vim integrated_service.py
# 找到第656行，修改为：
#   base_url="https://10.10.65.104:5030",

# 3. 重启服务
python3 integrated_service.py

# 4. 查看启动日志，确认连接成功
# 应该看到：✅ 成功获取appKey

# 5. 测试请求
curl -X POST http://127.0.0.1:5000/api/process ...
```

---

## 📝 相关代码位置

| 文件 | 行号 | 说明 |
|------|------|------|
| `integrated_service.py` | 52 | `llm_client` 全局变量声明 |
| `integrated_service.py` | 650-680 | `startup_event()` 初始化函数 |
| `integrated_service.py` | 656 | LLM 服务器地址配置 |
| `integrated_service.py` | 309 | 场景1调用 `llm_client.chat()` |
| `custom_llm_client.py` | 35 | `_get_app_key()` 获取密钥 |
| `custom_llm_client.py` | 62 | 连接失败抛出异常 |

---

## 📞 如需帮助

1. 确认 LLM 服务器的实际地址和端口
2. 测试 LLM 服务器是否可连接
3. 检查防火墙和网络配置
4. 查看完整的启动日志

