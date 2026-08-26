# Docker 镜像构建验证总结

## 镜像信息

| 项目 | 值 |
|------|-----|
| 镜像名 | `gmphr-integrated-service:202511221750_1.0.2_amd64_xg_xd5` |
| 镜像 ID | `1bf4621f415c` |
| 镜像大小 | 3.47 GB |
| 构建时间 | 约 10 秒（大部分层命中缓存） |
| 目标平台 | `linux/amd64` |

构建输出示例：

```
[+] Building 10.0s (24/24) FINISHED
✅ 所有层构建成功
✅ 大部分层使用缓存（CACHED），构建速度很快
```

---

## 验证命令

以下命令统一使用镜像标签，可按需替换：

```bash
IMAGE=gmphr-integrated-service:202511221750_1.0.2_amd64_xg_xd5
PLATFORM=linux/amd64
```

### 1. 核心 Python 包

```bash
docker run --rm --platform $PLATFORM $IMAGE \
  python -c "import torch, numpy, pandas, faiss, jieba; print('✅ 所有包导入成功!')"
```

### 2. 额外依赖（pypinyin）

```bash
docker run --rm --platform $PLATFORM $IMAGE \
  python -c "import pypinyin; print('✅ pypinyin 导入成功')"
```

### 3. 应用模块

```bash
docker run --rm --platform $PLATFORM $IMAGE \
  python -c "
from custom_llm_client import CustomLLMClient
from tag import SimpleAnalysisSystem
from candidate_matcher_pinyin_optimized import CandidateMatcherWithPinyin
print('✅ 所有应用模块导入成功!')
"
```

---

## 验证清单

| 检查项 | 状态 |
|--------|------|
| 镜像构建成功 | ✅ |
| 核心 Python 包导入 | ✅ |
| pypinyin 安装 | ✅ |
| 应用模块导入 | ✅ |
| 离线包安装 | ✅ |
| 额外依赖安装 | ✅ |
| 模型文件复制 | ✅ |
| 配置文件复制 | ✅ |
| FAISS 数据复制 | ✅ |

---


```

---

## 运行容器

### 开发调试模式（当前默认，支持热更新）

`Dockerfile` 当前配置（约第 114–117 行）：

```dockerfile
# 生产环境：直接运行应用
# CMD ["python", "integrated_service.py"]

# 开发调试模式：使用 sleep infinity
CMD ["sleep", "infinity"]
```

**启动容器**：

```bash
docker run -d \
  --name gmphr-service-debug \
  --platform linux/amd64 \
  -p 5000:5000 \
  -e LLM_BASE_URL=http://<llm-host>:5030 \
  -e LLM_APP_ID=<app-id> \
  -e LLM_APP_SECRET=<app-secret> \
  -e LLM_REL_APP_ID=<rel-app-id> \
  gmphr-integrated-service:202511221750_1.0.2_amd64_xg_xd5
```

**进入容器并启动服务**：

```bash
# 进入容器
docker exec -it gmphr-service-debug /bin/bash

# 后台启动应用
python integrated_service.py >> output.log 2>&1 &
```

### 热更新流程

容器内修改代码后，按以下步骤重启服务：

```bash
# 1. 查找进程 PID
ps aux 

# 2. 停止旧进程（将 <PID> 替换为实际进程号）
kill -9 <PID>

# 3. 修改代码
vim xx.py

# 4. 重新启动
python integrated_service.py >> output.log 2>&1 &
```

### 生产环境模式

修改 `Dockerfile` 启动命令：

```dockerfile
# 生产环境：直接运行应用
CMD ["python", "integrated_service.py"]

# 开发调试模式：使用 sleep infinity
# CMD ["sleep", "infinity"]
```

重新构建并运行：

```bash
docker build --platform linux/amd64 \
  -t gmphr-integrated-service:202511221750_1.0.2_amd64_xg_xd5 \
  .

docker run -d \
  --platform linux/amd64 \
  -p 5000:5000 \
  -e LLM_BASE_URL=http://<llm-host>:5030 \
  -e LLM_APP_ID=<app-id> \
  -e LLM_APP_SECRET=<app-secret> \
  -e LLM_REL_APP_ID=<rel-app-id> \
  gmphr-integrated-service:202511221750_1.0.2_amd64_xg_xd5
```

---

## 结论

镜像构建与验证均已通过，可直接使用。

**后续建议**：

1. 按场景选择开发/生产启动方式
2. 运行容器并调用 `/health`、`/api/process` 做联调
3. 导出镜像用于分发：`docker save -o gmphr-integrated-service.tar <镜像名>`
.