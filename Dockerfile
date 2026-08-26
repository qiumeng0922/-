# =============================================================================
# gmphr-integrated-service 干部考察智能选拔集成服务 Dockerfile
# 版本: 1.0.1
# 基于: gmphr-integrated-service_202511161510_1.0.1_amd64_xg_xd2_加上包版本
# =============================================================================

FROM python:3.9-slim

LABEL description="干部考察智能选拔集成服务 - 支持4个场景 + 智能候选人识别"
LABEL version="1.0.1"

# 设置工作目录
WORKDIR /app



# =============================================================================
# 安装系统依赖和调试工具
# =============================================================================
RUN apt-get update && \
    apt-get install -y vim procps iproute2 net-tools telnet curl wget && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# =============================================================================
# 安装 Python 依赖（使用离线包）
# =============================================================================
# 复制离线包目录
COPY offline_wheels /tmp/wheels

# 先安装所有离线包（排除 virtualenv）
RUN pip install --no-cache-dir --no-index --find-links /tmp/wheels \
    $(ls /tmp/wheels/*.whl 2>/dev/null | grep -v virtualenv | tr '\n' ' ') && \
    if ls /tmp/wheels/*.tar.gz 1> /dev/null 2>&1; then \
        pip install --no-cache-dir --no-index --find-links /tmp/wheels /tmp/wheels/*.tar.gz; \
    fi

# 安装额外的依赖包（不在离线包中的）
# 只安装 requirements_extra.txt 中的包（如 pypinyin），其他包已在 offline_wheels 中
COPY requirements_extra.txt /tmp/requirements_extra.txt
RUN pip install --no-cache-dir -r /tmp/requirements_extra.txt

# 验证关键包安装成功
RUN python -c "import fastapi, transformers, torch, faiss, jieba, pypinyin; print('✅ 关键依赖安装成功')"

# =============================================================================
# 复制模型文件
# =============================================================================
COPY app/models/ /app/models/
RUN chmod -R 755 /app/models && \
    ls -lh /app/models/models--shibing624--text2vec-base-chinese/blobs/ 2>/dev/null | head -3 && \
    echo "✅ 模型文件复制成功"

# =============================================================================
# 复制应用代码和配置文件
# =============================================================================
# 复制核心 Python 模块
COPY app/integrated_service.py /app/
COPY app/custom_llm_client.py /app/
COPY app/tag.py /app/
COPY app/candidate_matcher_pinyin_optimized.py /app/

# 复制配置文件
COPY app/tag_library.json /app/
COPY app/candidate_library.json /app/
COPY app/candidate_vectors.pkl /app/

# 复制 FAISS 数据
COPY app/faiss_data/ /app/faiss_data/

# 设置文件权限
RUN chmod +x /app/*.py

# =============================================================================
# 环境变量配置
# =============================================================================
# 模型缓存目录
ENV MODEL_CACHE_DIR=/app/models

# Python 输出不缓冲（方便实时查看日志）
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# 大模型 API 配置（使用默认值，可在运行时通过环境变量覆盖）
# 注意：敏感信息（如 APP_SECRET）建议通过运行时环境变量传递，而不是硬编码在镜像中
ENV LLM_BASE_URL=http://10.10.65.104:5030
ENV LLM_APP_ID=1001300033
# LLM_APP_SECRET 和 LLM_REL_APP_ID 建议在运行时通过 -e 参数传递
# ENV LLM_APP_SECRET=24e74daf74124b0b96c9cb113162a976
# ENV LLM_REL_APP_ID=390949940

# 标签库路径
ENV TAG_LIBRARY_PATH=/app/tag_library.json
ENV CANDIDATE_LIBRARY_PATH=/app/candidate_library.json

# 服务端口
ENV API_PORT=5000

# =============================================================================
# 暴露端口
# =============================================================================
EXPOSE 5000

# =============================================================================
# 健康检查
# =============================================================================
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:5000/health || exit 1

# =============================================================================
# 启动命令
# =============================================================================
# 生产环境：直接运行应用
#CMD ["python", "integrated_service.py"]

# 开发调试模式：使用 sleep infinity
CMD ["sleep", "infinity"]


# 开发调试模式（如果需要）：使用 sleep infinity
# CMD ["sleep", "infinity"]
