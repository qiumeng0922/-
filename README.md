# 干部考察智能选拔集成服务

基于 FastAPI 的后端服务，对接企业内部大模型，为干部考察场景提供会议总结生成、智能标签分析与候选人姓名识别。

- **技术栈**：Python 3.9 · FastAPI · text2vec · FAISS · Docker
- **默认端口**：`5000`
- **当前主入口**：`app/integrated_service_request(接口更改).py`

## 功能说明

| 能力 | 说明 |
|------|------|
| 会议总结 | 根据谈话转写内容，调用内部 LLM 生成规范化考察记录 |
| 智能标签 | 基于 text2vec 向量检索 + FAISS，从标签库匹配多维度评价标签 |
| 候选人识别 | 拼音优化匹配，辅助校验被推荐人姓名 |
| 标签去重 | 支持 LLM 语义去重，详见 [LLM标签去重功能说明.md](LLM标签去重功能说明.md) |

### 场景类型（`postLevel`）

| 值 | 场景 |
|----|------|
| `1` | 谈话推荐 |
| `2` | 深入考察 |
| `3` | 延申考察 |
| `4` | 人选面谈 |

### 请求模式（`request_type`）

| 值 | 说明 |
|----|------|
| `1-1` | 仅返回会议总结，`content` 为谈话内容列表 |
| `1-2` | 仅返回标签，`content` 可为谈话列表或已生成的总结文本 |

## 目录结构

```
.
├── app/
│   ├── integrated_service_request(接口更改).py   # 主服务入口
│   ├── custom_llm_client.py                      # 内部大模型客户端
│   ├── tag.py                                    # 标签分析系统
│   ├── candidate_matcher_pinyin_optimized.py     # 候选人拼音匹配
│   ├── tag_library.json                          # 标签库
│   ├── candidate_library.json                    # 候选人库
│   ├── candidate_vectors.pkl                     # 候选人向量缓存
│   ├── faiss_data/                               # FAISS 索引
│   └── models/                                   # text2vec 本地模型
├── offline_wheels/                               # 离线 Python 依赖
├── Dockerfile
├── docker-compose.local-prod.yml
└── requirements_extra.txt
```

`app/` 下另有带日期的历史版本文件，仅供备份参考。

> **Docker 部署注意**：`Dockerfile` 入口为 `app/integrated_service.py`。部署前请执行：
>
> ```bash
> cp "app/integrated_service_request(接口更改).py" app/integrated_service.py
> ```

## 环境要求

- Python 3.9
- 可访问企业内部大模型 API
- 推荐内存 ≥ 4GB

## 快速开始

### 本地运行

```bash
python3.9 -m venv .venv
source .venv/bin/activate

pip install --no-index --find-links=offline_wheels $(ls offline_wheels/*.whl | tr '\n' ' ')
pip install offline_wheels/jieba-0.42.1.tar.gz
pip install -r requirements_extra.txt

cd app
python "integrated_service_request(接口更改).py"
```

### Docker Compose

```bash
cp "app/integrated_service_request(接口更改).py" app/integrated_service.py
docker compose -f docker-compose.local-prod.yml up --build
```

### Docker 镜像

```bash
docker build -t gmphr-integrated-service:local .
docker run -d -p 5000:5000 \
  -e LLM_BASE_URL=http://<llm-host>:5030 \
  -e LLM_APP_ID=<app-id> \
  -e LLM_APP_SECRET=<app-secret> \
  -e LLM_REL_APP_ID=<rel-app-id> \
  gmphr-integrated-service:local
```

## 环境变量

| 变量 | 说明 |
|------|------|
| `API_PORT` | 服务端口，默认 `5000` |
| `LLM_BASE_URL` | 大模型服务地址 |
| `LLM_APP_ID` | 应用 ID |
| `LLM_APP_SECRET` | 应用密钥，勿提交到代码库 |
| `LLM_REL_APP_ID` | 关联应用 ID |
| `MODEL_CACHE_DIR` | 模型缓存目录 |
| `TAG_LIBRARY_PATH` | 标签库路径 |
| `CANDIDATE_LIBRARY_PATH` | 候选人库路径 |

## API

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/` | 服务信息与场景列表 |
| `GET` | `/health` | 健康检查 |
| `POST` | `/api/process` | 主处理接口 |

### 请求示例

```json
{
  "name": "张三",
  "appointId": "task-001",
  "planId": "plan-001",
  "speakId": "speak-001",
  "postLevel": 1,
  "request_type": "1-2",
  "content": [
    {
      "start": 0,
      "end": 5000,
      "result": "我推荐李四同志担任处长..."
    }
  ]
}
```

### 响应说明

- `request_type=1-1`：返回 `output.response`（会议总结）
- `request_type=1-2`：返回 `output.tags`（树形标签结构）

## 首次启动

1. **候选人向量**：`candidate_vectors.pkl` 不存在时会自动向量化（约 30–60 秒），详见 [app/生成候选人向量文件说明.md](app/生成候选人向量文件说明.md)。
2. **模型加载**：`text2vec-base-chinese` 已内置，无需联网下载。
3. **LLM 连通性**：启动时会获取 `appKey`，请确保网络可达且密钥配置正确。

## 相关文档

- [构建验证总结](构建验证总结.md)
- [LLM 连接错误解决方案](LLM连接错误解决方案.md)
- [离线依赖清单](offline_wheels/下载完成清单.md)

## 常见问题

| 问题 | 处理 |
|------|------|
| 找不到 `integrated_service.py` | 按上文复制主服务文件 |
| 每次启动都向量化候选人 | 确认 `app/candidate_vectors.pkl` 已生成 |
| ARM Mac 构建 amd64 镜像警告 | 加 `--platform linux/amd64` |
| 接口联调 | 使用 `app/concurrency_test.py` 或 `curl` 调用 `/api/process` |
