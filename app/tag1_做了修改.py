#!/usr/bin/env python3
"""
#可用,但是生成内容质量一般
政务文本分析系统 - 简化版
解决依赖冲突问题，使用FAISS + 原生transformers

功能特点：
- 使用FAISS高性能向量检索
- 原生transformers模型（避免sentence-transformers冲突）
- 五维标签分析
- 支持结构化谈话内容分析
- 智能缓存机制
- 句子级相似度计算：计算每个句子与标签的相似度，取最高值作为最终相似度

使用方法：
python simple_analysis_system.py [port]
"""

import os
import sys
import json
import time
import logging
import pickle
import hashlib
import traceback
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from threading import RLock
from collections import OrderedDict, Counter, defaultdict
from datetime import datetime
import re
from multiprocessing import Pool, cpu_count
from functools import partial

#修改时间(20251225) - 禁用huggingface tokenizers并行以避免fork警告
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
#修改结束(20251225)

# 核心依赖
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import jieba

# FastAPI相关
from fastapi import FastAPI, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
import uvicorn
import requests

# 导入自定义LLM客户端
from custom_llm_client import CustomLLMClient


try:
    from transformers import AutoTokenizer, AutoModel
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("警告: transformers未安装，将使用TF-IDF特征")

# FAISS向量数据库
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("警告: FAISS未安装，将使用内存存储")

# ==================== 配置管理 ====================

class Config:
    """系统配置类"""
    
    # API配置
    API_HOST = os.getenv("API_HOST", "0.0.0.0")
    API_PORT = int(os.getenv("API_PORT", "8000"))
    
    # 模型配置（使用原生transformers）
    DEFAULT_MODEL = os.getenv("MODEL_NAME", "shibing624/text2vec-base-chinese")
    MODEL_CACHE_DIR = os.getenv("MODEL_CACHE_DIR", "./models")
    
    # 标签库配置
    TAG_LIBRARY_PATH = os.getenv("TAG_LIBRARY_PATH", "./tag_library.json")
    
    # FAISS配置
    USE_FAISS = FAISS_AVAILABLE and os.getenv("USE_FAISS", "true").lower() == "true"
    FAISS_INDEX_TYPE = os.getenv("FAISS_INDEX_TYPE", "Flat")
    FAISS_CACHE_SIZE = int(os.getenv("FAISS_CACHE_SIZE", "1000"))
    FAISS_PERSIST_PATH = os.getenv("FAISS_PERSIST_PATH", "./faiss_data")
    
    # 相似度配置 - 根据用户要求调整
    DEFAULT_SIMILARITY_THRESHOLD = float(os.getenv("DEFAULT_SIMILARITY_THRESHOLD", "0.6"))  # 相似度阈值，只保留高度相关的标签
    DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "3"))
    
    # 标签去重阈值
    TAG_DEDUPLICATION_THRESHOLD = 0.7  # 0.7以上视为重复标签
    
    # TF-IDF特性适配阈值
    TFIDF_THRESHOLDS = {
        "exact_match": 0.85,      # 表面词汇完全匹配
        "partial_match": 0.45,    # 部分词汇重叠（提升到接近0.6的水平）
        "synonym_boost": 0.15,    # 同义词补偿
        "word_order_penalty": 0.1 # 词序无关性补偿
    }
    
    TRANSFORMERS_THRESHOLDS = {
        "semantic_match": 0.5,   # 标准语义匹配阈值 - 进一步降低到0.50
        "context_match": 0.5,    # 上下文相关匹配 - 进一步降低到0.50
        "direct_match_limit": 0.9 # 直接匹配上限
    }
    
    # 维度权重配置
    DIMENSION_WEIGHTS = {
        "政治表现": 1.2,
        "作风特点": 1.1, 
        "品质特点": 1.0,
        "个性特点": 0.9,
        "高频词汇": 0.8
    }
    
    # 各维度标签数量上限（不再是目标，而是最大值）
    DIMENSION_MAX_COUNTS = {
        "政治表现": 4,  # 最多4个
        "作风特点": 8,  # 最多8个
        "个性特点": 4,  # 最多4个
        "品质特点": 8,  # 最多8个
        "高频词汇": 8   # 最多8个
    }
    
    # AI生成标签的相似度要求
    AI_GENERATION_SIMILARITY_THRESHOLD = 0.60  # 60%相似度要求
    
    # 多进程配置
    USE_MULTIPROCESSING = os.getenv("USE_MULTIPROCESSING", "true").lower() == "true"
    MAX_WORKERS = int(os.getenv("MAX_WORKERS", str(max(1, cpu_count() - 1))))  # 默认使用CPU核心数-1

# ==================== 数据模型 ====================

class TalkContent(BaseModel):
    """谈话内容模型"""
    name: str = Field(..., description="谈话人姓名")
    talkText: str = Field(..., description="谈话文本内容")
    voiceStartTime: float = Field(default=0.0, description="语音开始时间")

class StructuredAnalysisRequest(BaseModel):
    """结构化分析请求模型"""
    type: str = Field(..., description="分析类型")
    talkContent: List[TalkContent] = Field(..., description="谈话内容列表")
    top_k_per_dimension: int = Field(default=3, description="每个维度返回的标签数量", ge=1, le=10)
    similarity_threshold: float = Field(default=0.6, description="相似度阈值", ge=0.0, le=1.0)

class SimpleAnalysisRequest(BaseModel):
    """简单分析请求模型"""
    content: str = Field(..., description="文本内容", min_length=1, max_length=2000)
    top_k_per_dimension: int = Field(default=3, description="每个维度返回的标签数量", ge=1, le=10)
    similarity_threshold: float = Field(default=0.6, description="相似度阈值", ge=0.0, le=1.0)

class ContentItem(BaseModel):
    """内容项模型（前端格式）"""
    speakerItem: Optional[Dict[str, Any]] = Field(default=None, description="发言人信息")
    start: int = Field(..., description="开始时间(毫秒)")
    end: int = Field(..., description="结束时间(毫秒)")
    result: str = Field(..., description="谈话内容")
    resultTemp: Optional[str] = Field(default="", description="临时结果")
    words: Optional[List[Any]] = Field(default_factory=list, description="词汇列表")
    id: Optional[int] = Field(default=None, description="ID")
    msgtype: Optional[str] = Field(default=None, description="消息类型")

class FrontendAnalysisRequest(BaseModel):
    """前端格式分析请求模型"""
    name: str = Field(..., description="姓名")
    appointId: str = Field(..., description="预约ID")
    planId: str = Field(..., description="计划ID")
    speakId: str = Field(..., description="说话ID")
    postLevel: int = Field(..., description="岗位级别")
    content: List[ContentItem] = Field(..., description="内容列表")
    top_k_per_dimension: Optional[int] = Field(default=3, description="每个维度返回的标签数量", ge=1, le=10)
    similarity_threshold: Optional[float] = Field(default=0.6, description="相似度阈值", ge=0.0, le=1.0)

class AnalysisResponse(BaseModel):
    """分析响应模型"""
    success: bool = Field(..., description="请求是否成功")
    message: str = Field(..., description="响应消息")
    data: Optional[Dict[str, Any]] = Field(default=None, description="响应数据")

# ==================== 缓存管理 ====================

class LRUCache:
    """线程安全的LRU缓存"""
    
    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self.cache = OrderedDict()
        self.lock = RLock()
    
    def get(self, key: str) -> Optional[Any]:
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
            return None
    
    def put(self, key: str, value: Any) -> None:
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                self.cache[key] = value
            else:
                if len(self.cache) >= self.max_size:
                    self.cache.popitem(last=False)
                self.cache[key] = value
    
    def clear(self) -> None:
        with self.lock:
            self.cache.clear()
    
    def size(self) -> int:
        with self.lock:
            return len(self.cache)

# ==================== 多进程辅助函数 ====================

def _preprocess_text_worker(text: str) -> str:
    """文本预处理工作函数（用于多进程）"""
    text = re.sub(r'\s+', ' ', text.strip())
    text = re.sub(r'[^\u4e00-\u9fff\w\s，。！？；：""''（）【】]', '', text)
    return text

def _expand_synonyms_worker(args: Tuple[str, Dict[str, List[str]]]) -> str:
    """同义词扩展工作函数（用于多进程）"""
    text, synonym_dict = args
    expanded_text = text
    for word, synonyms in synonym_dict.items():
        if word in text:
            synonym_addition = ' '.join(synonyms[:2])
            expanded_text += f" {synonym_addition}"
    return expanded_text

def _jieba_process_worker(text: str) -> str:
    """jieba分词工作函数（用于多进程）"""
    words = jieba.lcut(text)
    ordered_words = []
    for i, word in enumerate(words):
        if len(word) > 1:
            if i < len(words) // 3:
                ordered_words.append(f"{word}_start")
            elif i > 2 * len(words) // 3:
                ordered_words.append(f"{word}_end")
            else:
                ordered_words.append(word)
        else:
            ordered_words.append(word)
    return ' '.join(ordered_words)

def _validate_tag_worker(args: Tuple[str, np.ndarray, List[np.ndarray], List[str], float]) -> Optional[Tuple[str, float, str]]:
    """验证标签工作函数（用于多进程）"""
    tag, tag_vector, sentence_vectors, unmatched_sentences, similarity_threshold = args
    max_similarity = 0.0
    best_sentence = ""
    
    for j, sentence_vector in enumerate(sentence_vectors):
        similarity = cosine_similarity(
            tag_vector.reshape(1, -1),
            sentence_vector.reshape(1, -1)
        )[0][0]
        
        if similarity > max_similarity:
            max_similarity = similarity
            best_sentence = unmatched_sentences[j]
    
    if max_similarity >= similarity_threshold:
        return (tag, max_similarity, best_sentence)
    return None

def _calculate_similarity_worker(args: Tuple[np.ndarray, np.ndarray]) -> float:
    """计算相似度工作函数（用于多进程）"""
    tag_vector, sentence_vector = args
    similarity = cosine_similarity(
        tag_vector.reshape(1, -1),
        sentence_vector.reshape(1, -1)
    )[0][0]
    return float(similarity)

def _calculate_similarity_pair_worker(args: Tuple[int, int, np.ndarray, np.ndarray, float]) -> Optional[Tuple[int, int]]:
    """计算标签对相似度的工作函数（用于多进程）"""
    i, j, tag1_vector, tag2_vector, threshold = args
    similarity = cosine_similarity(
        tag1_vector.reshape(1, -1),
        tag2_vector.reshape(1, -1)
    )[0][0]
    
    if similarity >= threshold:
        return (i, j)
    return None
#多进程计算高频词汇匹配(修改时间 20251225)
def _calculate_match_worker(task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """计算高频词汇匹配的工作函数（用于多进程）"""
    similarity_threshold = task.get("threshold", 0.6)
    
    similarity = cosine_similarity(
        task["sentence_vector"].reshape(1, -1),
        task["tag_vector"].reshape(1, -1)
    )[0][0]
    
    if similarity >= similarity_threshold:
        return {
            "tag": task["tag_name"],
            "vector": task["tag_vector"],
            "similarity": similarity,
            "dimension": task["dimension"],
            "sentence_idx": task["sentence_idx"]
        }
    return None
#修改结束(20251225)

#多进程优化worker函数(修改时间 20251225)
def _log_similarity_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    """计算标签与句子相似度的工作函数（用于日志输出）"""
    tag_vector = task["tag_vector"]
    sentence_vectors = task["sentence_vectors"]
    tag_name = task["tag_name"]
    
    # 计算该标签与所有句子的相似度，找出最匹配的句子
    max_sim = 0.0
    max_sent_idx = 0
    
    for i, sentence_vector in enumerate(sentence_vectors):
        similarity = cosine_similarity(
            tag_vector.reshape(1, -1),
            sentence_vector.reshape(1, -1)
        )[0][0]
        
        if similarity > max_sim:
            max_sim = similarity
            max_sent_idx = i
    
    return {
        "tag_name": tag_name,
        "max_similarity": float(max_sim),
        "max_sentence_idx": max_sent_idx,
        "dimension": task.get("dimension", ""),
        "source": task.get("source", "library")
    }

def _calculate_sentence_similarity_worker(task: Dict[str, Any]) -> float:
    """计算标签与句子最大相似度的工作函数"""
    tag_vector = task["tag_vector"]
    sentence_vectors = task["sentence_vectors"]
    
    max_similarity = 0.0
    for sentence_vector in sentence_vectors:
        similarity = cosine_similarity(
            tag_vector.reshape(1, -1),
            sentence_vector.reshape(1, -1)
        )[0][0]
        max_similarity = max(max_similarity, similarity)
    
    return float(max_similarity)

def _validate_tag_similarity_worker(task: Dict[str, Any]) -> Tuple[str, float]:
    """验证AI生成标签的相似度工作函数"""
    tag_name = task["tag_name"]
    tag_vector = task["tag_vector"]
    sentence_vectors = task["sentence_vectors"]
    
    max_similarity = 0.0
    for sentence_vector in sentence_vectors:
        similarity = cosine_similarity(
            tag_vector.reshape(1, -1),
            sentence_vector.reshape(1, -1)
        )[0][0]
        max_similarity = max(max_similarity, similarity)
    
    return (tag_name, float(max_similarity))

def _match_word_to_dimension_worker(task: Dict[str, Any]) -> List[Dict[str, Any]]:
    """高频词与单个维度标签匹配的工作函数（用于多进程）"""
    dimension = task["dimension"]
    word_info = task["word_info"]
    word_vector = task["word_vector"]
    tag_vectors_list = task["tag_vectors"]
    similarity_threshold = task["similarity_threshold"]
    
    best_similarity = 0.0
    best_tag = None
    
    for tag_info in tag_vectors_list:
        similarity = cosine_similarity(
            word_vector.reshape(1, -1),
            tag_info["vector"].reshape(1, -1)
        )[0][0]
        
        if similarity > best_similarity and similarity >= similarity_threshold:
            best_similarity = similarity
            best_tag = tag_info["tag"]
    
    if best_tag:
        return [{
            'dimension': dimension,
            'word': word_info['word'],
            'tag': best_tag,
            'similarity': float(best_similarity),
            'rank': word_info['rank']
        }]
    return []
#修改结束(20251225)

# ==================== 文本编码器 ====================

class TextEncoder:
    """文本编码器 - 支持多种编码方式（GPU/CPU 自适应）"""
    
    def __init__(self, model_name: str = None, use_transformers: bool = True):
        self.model_name = model_name or Config.DEFAULT_MODEL
        self.use_transformers = use_transformers and TRANSFORMERS_AVAILABLE
        self.model = None
        self.tokenizer = None
        self.tfidf_vectorizer = None
        self.dimension = 768  # 默认维度
        
        # GPU/CPU 自动检测
        if TRANSFORMERS_AVAILABLE:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            device_name = "GPU" if torch.cuda.is_available() else "CPU"
            logger.info(f"🚀 使用设备: {device_name} ({self.device})")
            if torch.cuda.is_available():
                logger.info(f"   GPU 型号: {torch.cuda.get_device_name(0)}")
                logger.info(f"   GPU 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        else:
            self.device = None
        
        self._initialize_encoder()
    
    def _initialize_encoder(self):
        """初始化编码器（离线环境优化）"""
        if self.use_transformers:
            try:
                logger.info(f"加载transformers模型: {self.model_name}")
                # 离线环境：优先使用本地缓存的模型
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    cache_dir=Config.MODEL_CACHE_DIR,
                    local_files_only=True  # 离线环境：强制使用本地文件
                )
                self.model = AutoModel.from_pretrained(
                    self.model_name,
                    cache_dir=Config.MODEL_CACHE_DIR,
                    local_files_only=True  # 离线环境：强制使用本地文件
                )
                
                # 将模型移动到目标设备（GPU 或 CPU）
                if self.device is not None:
                    self.model = self.model.to(self.device)
                    logger.info(f"✅ 模型已移动到: {self.device}")
                
                # 设置为评估模式
                self.model.eval()
                
                # 获取模型维度
                if hasattr(self.model.config, 'hidden_size'):
                    self.dimension = self.model.config.hidden_size
                
                logger.info(f"✅ transformers模型加载成功，维度: {self.dimension}")
                
            except Exception as e:
                logger.warning(f"transformers模型加载失败: {str(e)}")
                logger.info("回退到TF-IDF编码")
                self.use_transformers = False
                self._initialize_tfidf()
        else:
            self._initialize_tfidf()
    
    def _initialize_tfidf(self):
        """初始化TF-IDF编码器 - 针对特性优化"""
        # TF-IDF同义词扩展词典（应对一词多义问题）
        self.synonym_dict = {
            '负责': ['尽责', '担当', '承担'],
            '认真': ['严谨', '细致', '仔细'],
            '积极': ['主动', '热情', '进取'],
            '团结': ['协作', '合作', '配合'],
            '创新': ['革新', '改革', '突破'],
            '学习': ['钻研', '研究', '探索']
        }
        
        # 基于TF-IDF特性的优化配置，限制维度为768以保持一致性
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=768,         # 固定为768维度，与Transformers保持一致
            ngram_range=(1, 3),       # 扩展到3元语法减少词序影响
            stop_words=None,          # 保留停用词（政务文本中可能有意义）
            sublinear_tf=True,        # 使用对数TF减少高频词影响
            norm='l2',                # L2归一化提升相似度计算稳定性
            smooth_idf=True,          # 平滑IDF避免零除错误
            use_idf=True              # 确保使用IDF权重
        )
        # 为了与Transformers保持一致，固定TF-IDF维度为768
        self.dimension = 768
        logger.info("TF-IDF编码器初始化完成")
    
    def encode(self, texts: List[str]) -> np.ndarray:
        """编码文本列表"""
        if self.use_transformers:
            return self._encode_with_transformers(texts)
        else:
            return self._encode_with_tfidf(texts)
    
    def _encode_with_transformers(self, texts: List[str]) -> np.ndarray:
        """使用transformers编码（GPU/CPU 自适应）"""
        try:
            # 处理文本
            processed_texts = [self._preprocess_text(text) for text in texts]
            
            # 分词和编码
            inputs = self.tokenizer(
                processed_texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors='pt'
            )
            
            # 将输入移动到目标设备（GPU 或 CPU）
            if self.device is not None:
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # 前向传播
            with torch.no_grad():
                outputs = self.model(**inputs)
                
            # 池化获取句子向量
            embeddings = outputs.last_hidden_state
            attention_mask = inputs['attention_mask']
            
            # 平均池化
            embeddings = embeddings * attention_mask.unsqueeze(-1)
            embeddings = embeddings.sum(dim=1) / attention_mask.sum(dim=1, keepdim=True)
            
            # 移回 CPU 并转换为 numpy
            return embeddings.cpu().numpy()
            
        except Exception as e:
            logger.error(f"transformers编码失败: {str(e)}")
            # 回退到TF-IDF
            return self._encode_with_tfidf(texts)
    
    def _encode_with_tfidf(self, texts: List[str]) -> np.ndarray:
        """使用TF-IDF编码 - 针对特性优化（支持多进程）"""
        # 预处理文本 - 使用多进程加速
        if Config.USE_MULTIPROCESSING and len(texts) > 10:
            with Pool(processes=Config.MAX_WORKERS) as pool:
                processed_texts = pool.map(_preprocess_text_worker, texts)
        else:
            processed_texts = [self._preprocess_text(text) for text in texts]
        
        # 同义词扩展（应对TF-IDF无法处理一词多义的问题）- 使用多进程加速
        if Config.USE_MULTIPROCESSING and len(processed_texts) > 10:
            synonym_args = [(text, self.synonym_dict) for text in processed_texts]
            with Pool(processes=Config.MAX_WORKERS) as pool:
                expanded_texts = pool.map(_expand_synonyms_worker, synonym_args)
        else:
            expanded_texts = []
            for text in processed_texts:
                expanded_text = self._expand_synonyms(text)
                expanded_texts.append(expanded_text)
        
        # 中文分词 - 保留词序信息
        jieba_texts = []
        for text in expanded_texts:
            words = jieba.lcut(text)
            # 添加词序标记减少"A+B 和 B+A 相同"的问题
            ordered_words = []
            for i, word in enumerate(words):
                if len(word) > 1:  # 只对有意义的词添加位置权重
                    # 添加位置信息但不过度影响
                    if i < len(words) // 3:
                        ordered_words.append(f"{word}_start")
                    elif i > 2 * len(words) // 3:
                        ordered_words.append(f"{word}_end")
                    else:
                        ordered_words.append(word)
                else:
                    ordered_words.append(word)
            
            jieba_texts.append(' '.join(ordered_words))
        
        # TF-IDF向量化
        if not hasattr(self.tfidf_vectorizer, 'vocabulary_') or self.tfidf_vectorizer.vocabulary_ is None:
            # 首次训练
            vectors = self.tfidf_vectorizer.fit_transform(jieba_texts)
            # 确保向量维度为768
            if vectors.shape[1] != 768:
                vectors_dense = vectors.toarray() if hasattr(vectors, 'toarray') else vectors
                # 如果TF-IDF生成的特征数少于768，进行零填充
                if vectors_dense.shape[1] < 768:
                    padding = np.zeros((vectors_dense.shape[0], 768 - vectors_dense.shape[1]))
                    vectors = np.hstack([vectors_dense, padding])
                # 如果特征数多于768，截断到768
                else:
                    vectors = vectors_dense[:, :768]
                logger.info(f"TF-IDF向量已调整为768维，原始维度: {vectors_dense.shape[1]}")
            else:
                vectors = vectors.toarray() if hasattr(vectors, 'toarray') else vectors
        else:
            # 使用已训练的向量化器
            vectors = self.tfidf_vectorizer.transform(jieba_texts)
            # 同样确保维度一致性
            if vectors.shape[1] != 768:
                vectors_dense = vectors.toarray() if hasattr(vectors, 'toarray') else vectors
                if vectors_dense.shape[1] < 768:
                    padding = np.zeros((vectors_dense.shape[0], 768 - vectors_dense.shape[1]))
                    vectors = np.hstack([vectors_dense, padding])
                else:
                    vectors = vectors_dense[:, :768]
            else:
                vectors = vectors.toarray() if hasattr(vectors, 'toarray') else vectors
        
        return vectors
    
    def _expand_synonyms(self, text: str) -> str:
        """扩展同义词以提升TF-IDF匹配能力"""
        expanded_text = text
        
        for word, synonyms in self.synonym_dict.items():
            if word in text:
                # 添加同义词但降低权重（避免过度扩展）
                synonym_addition = ' '.join(synonyms[:2])  # 只取前2个同义词
                expanded_text += f" {synonym_addition}"
        
        return expanded_text
    
    def check_tag_similarity(self, tag1: str, tag2: str) -> float:
        """检查两个标签之间的相似度"""
        try:
            # 向量化两个标签
            vectors = self.encode([tag1, tag2])
            if len(vectors) == 2:
                similarity = cosine_similarity(
                    vectors[0].reshape(1, -1),
                    vectors[1].reshape(1, -1)
                )[0][0]
                return float(similarity)
            return 0.0
        except Exception as e:
            logger.warning(f"标签相似度计算失败: {str(e)}")
            return 0.0
    
    def _preprocess_text(self, text: str) -> str:
        """预处理文本"""
        # 清理文本
        text = re.sub(r'\s+', ' ', text.strip())
        text = re.sub(r'[^\u4e00-\u9fff\w\s，。！？；：""''（）【】]', '', text)
        return text

# ==================== FAISS向量存储 ====================

class FAISSVectorStore:
    """FAISS向量存储"""
    
    def __init__(self, dimension: int = 768, cache_size: int = 1000, persist_path: str = "./faiss_data"):
        if not FAISS_AVAILABLE:
            raise ImportError("FAISS未安装")
        
        self.faiss = faiss
        self.dimension = dimension
        self.persist_path = persist_path
        
        # 初始化索引
        self.index = self.faiss.IndexFlatIP(dimension)
        self.metadata = []
        self.id_to_index = {}
        self.index_to_id = {}
        self.next_index = 0
        
        # 初始化缓存
        self.search_cache = LRUCache(cache_size)
        
        os.makedirs(persist_path, exist_ok=True)
        logger.info(f"初始化FAISS向量存储: 维度={dimension}")
    
    def add_vectors(self, vectors: np.ndarray, metadata: List[Dict[str, Any]], ids: List[str] = None) -> None:
        """添加向量"""
        if vectors.shape[1] != self.dimension:
            raise ValueError(f"向量维度不匹配: 期望 {self.dimension}, 实际 {vectors.shape[1]}")
        
        # 归一化向量
        vectors = vectors.astype('float32')
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1
        vectors = vectors / norms
        
        # 添加向量
        start_index = self.next_index
        self.index.add(vectors)
        
        # 更新元数据
        for i, meta in enumerate(metadata):
            current_index = start_index + i
            self.metadata.append(meta)
            
            if ids and i < len(ids):
                vector_id = ids[i]
            else:
                vector_id = f"vec_{current_index}"
            
            self.id_to_index[vector_id] = current_index
            self.index_to_id[current_index] = vector_id
        
        self.next_index += len(vectors)
        self.search_cache.clear()
        
        logger.info(f"添加了 {len(vectors)} 个向量，总数: {self.next_index}")
    
    def search(self, query_vector: np.ndarray, k: int = 10, threshold: float = 0.0) -> List[Tuple[Dict[str, Any], float]]:
        """搜索相似向量"""
        if self.index.ntotal == 0:
            return []
        
        # 归一化查询向量
        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)
        query_vector = query_vector.astype('float32')
        
        norm = np.linalg.norm(query_vector)
        if norm > 0:
            query_vector = query_vector / norm
        
        # 执行搜索
        scores, indices = self.index.search(query_vector, min(k, self.index.ntotal))
        
        # 格式化结果
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and score >= threshold:
                if idx < len(self.metadata):
                    metadata = self.metadata[idx].copy()
                    metadata['vector_id'] = self.index_to_id.get(idx, f"vec_{idx}")
                    results.append((metadata, float(score)))
        
        return results
    
    def save(self, custom_path: str = None) -> None:
        """保存索引"""
        save_path = custom_path or self.persist_path
        os.makedirs(save_path, exist_ok=True)
        
        # 保存FAISS索引
        index_file = os.path.join(save_path, "faiss_index.bin")
        self.faiss.write_index(self.index, index_file)
        
        # 保存元数据
        metadata_file = os.path.join(save_path, "metadata.pkl")
        with open(metadata_file, 'wb') as f:
            pickle.dump({
                'metadata': self.metadata,
                'id_to_index': self.id_to_index,
                'index_to_id': self.index_to_id,
                'next_index': self.next_index,
                'dimension': self.dimension
            }, f)
        
        logger.info(f"索引已保存到: {save_path}")
    
    def load(self, custom_path: str = None) -> bool:
        """加载索引"""
        load_path = custom_path or self.persist_path
        
        try:
            # 加载FAISS索引
            index_file = os.path.join(load_path, "faiss_index.bin")
            if os.path.exists(index_file):
                self.index = self.faiss.read_index(index_file)
            else:
                return False
            
            # 加载元数据
            metadata_file = os.path.join(load_path, "metadata.pkl")
            if os.path.exists(metadata_file):
                with open(metadata_file, 'rb') as f:
                    data = pickle.load(f)
                    self.metadata = data['metadata']
                    self.id_to_index = data['id_to_index']
                    self.index_to_id = data['index_to_id']
                    self.next_index = data['next_index']
            else:
                return False
            
            logger.info(f"索引已加载: {self.index.ntotal} 个向量")
            return True
            
        except Exception as e:
            logger.error(f"加载索引失败: {str(e)}")
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            'storage_type': 'FAISS',
            'total_vectors': self.index.ntotal if self.index else 0,
            'dimension': self.dimension,
            'cache_size': self.search_cache.size()
        }
    
    def clear_cache(self) -> None:
        """清空缓存"""
        self.search_cache.clear()

# ==================== 高频词汇分析 ====================

class FrequencyAnalyzer:
    """高频词汇分析器"""
    
    def __init__(self):
        # 中文停用词表
        self.stop_words = {
            '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', 
            '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', 
            '没有', '看', '好', '自己', '这', '那', '来', '为', '个', '把', '他', 
            '她', '它', '们', '这个', '那个', '什么', '怎么', '为什么', '因为',
            '所以', '但是', '然后', '如果', '虽然', '能够', '可以', '应该', '需要', 
            '可能', '比较', '非常', '特别', '主要', '基本', '一般', '主任', '领导', 
            '同志', '干部', '工作', '进行', '开展', '实施', '推进'
        }
        
        # 政务领域专业词汇
        self.domain_words = {
            '党性', '政治', '理论', '学习', '执行', '落实', '责任', '担当', '创新',
            '协调', '沟通', '组织', '管理', '服务', '群众', '基层', '改革', '发展',
            '廉洁', '正直', '务实', '严谨', '细致', '敬业', '勤勉', '团结', '协作'
        }
    
    def extract_high_frequency_words(self, text: str, top_k: int = 20) -> List[Dict[str, Any]]:
        """提取高频词汇"""
        # 分词
        words = jieba.lcut(text)
        
        # 过滤词汇
        filtered_words = []
        for word in words:
            cleaned_word = re.sub(r'[^\u4e00-\u9fff\w]', '', word)
            
            if (len(cleaned_word) >= 2 and 
                cleaned_word not in self.stop_words and
                not cleaned_word.isdigit()):
                filtered_words.append(cleaned_word)
        
        # 统计频率
        word_counter = Counter(filtered_words)
        total_words = len(filtered_words)
        
        # 计算权重分数
        word_stats = []
        for word, count in word_counter.items():
            tf = count / total_words
            domain_weight = 1.5 if word in self.domain_words else 1.0
            length_weight = min(1.0 + (len(word) - 2) * 0.1, 2.0)
            weighted_score = tf * domain_weight * length_weight
            
            word_stats.append({
                'word': word,
                'count': count,
                'frequency': tf,
                'weighted_score': weighted_score,
                'domain_boost': word in self.domain_words,
                'length_boost': length_weight > 1.0
            })
        
        # 排序并添加排名
        word_stats.sort(key=lambda x: x['weighted_score'], reverse=True)
        
        high_freq_words = []
        for i, stats in enumerate(word_stats[:top_k]):
            stats['rank'] = i + 1
            stats['frequency'] = round(stats['frequency'], 4)
            stats['weighted_score'] = round(stats['weighted_score'], 4)
            high_freq_words.append(stats)
        
        return high_freq_words

# ==================== AI标签生成器 ====================

class AITagGenerator:
    """AI标签生成器 - 使用自定义大模型接口（CustomLLMClient）"""
    
    def __init__(self):
        # 从环境变量获取配置参数（如果环境变量未设置，使用默认值）
#        self.base_url = os.getenv("LLM_BASE_URL", "https://10.10.65.104:5030")
        self.base_url = os.getenv("LLM_BASE_URL", "https://127.0.0.1:5030")
        self.app_id = os.getenv("LLM_APP_ID", "1001300033")  # 默认配置
        self.app_secret = os.getenv("LLM_APP_SECRET", "24e74daf74124b0b96c9cb113162a976")  # 默认配置
        self.rel_app_id = os.getenv("LLM_REL_APP_ID", "390532605")  # 默认配置
        
        # 检查配置是否完整
        if not all([self.app_id, self.app_secret, self.rel_app_id]):
            self.available = False
            logger.warning("⚠️ 未配置完整的LLM参数，AI标签生成功能将不可用")
            self.llm_client = None
        else:
            try:
                # 初始化自定义LLM客户端
                self.llm_client = CustomLLMClient(
                    base_url=self.base_url,
                    app_id=int(self.app_id),
                    app_secret=self.app_secret,
                    rel_app_id=int(self.rel_app_id)
                )
                self.available = True
                logger.info(f"✅ 自定义大模型客户端初始化完成")
                logger.info(f"   服务地址: {self.base_url}")
                logger.info(f"   应用ID: {self.app_id}")
            except Exception as e:
                self.available = False
                self.llm_client = None
                logger.error(f"❌ 自定义大模型客户端初始化失败: {str(e)}")
    
    def is_available(self) -> bool:
        """检查自定义LLM客户端是否可用"""
        return self.available and self.llm_client is not None
    
    def generate_tags_for_all_dimensions(self, unmatched_sentences: List[str], 
                                         dimensions_info: List[Dict[str, Any]],
                                         full_content: str = None) -> Dict[str, List[str]]:
        """一次性为所有维度生成标签（只调用一次AI）"""
        if not self.is_available():
            logger.warning("自定义LLM API不可用，无法生成标签")
            return {}
        
        if not unmatched_sentences:
            logger.warning("没有未匹配的句子，无法生成标签")
            return {}
        
        try:
            # 构建包含所有维度要求的提示词
            prompt = self._build_prompt_for_all_dimensions(
                unmatched_sentences, dimensions_info, full_content
            )
            
            # 只调用一次AI
            logger.info("🤖 调用AI生成所有维度的标签（一次性调用）")
            # 注意：完整的prompt和响应会在 _call_llm_api 中打印
            response = self._call_llm_api(prompt)
            
            # 解析生成的标签，按维度分类
            all_generated_tags = self._parse_tags_by_dimension(response, dimensions_info)
            
            logger.info(f"✅ AI一次性为{len(dimensions_info)}个维度生成了标签:")
            for dimension, tags in all_generated_tags.items():
                logger.info(f"  {dimension}: {len(tags)}个标签 - {tags}")
            
            return all_generated_tags
            
        except Exception as e:
            logger.error(f"自定义LLM标签生成失败: {str(e)}")
            return {}
    
    def generate_tags_for_dimension_from_sentences(self, unmatched_sentences: List[str], 
                                                   dimension: str, needed_count: int, 
                                                   full_content: str = None,
                                                   existing_tags: List[str] = None) -> List[str]:
        """为指定维度从未匹配的句子中生成标签（已废弃，保留用于兼容）"""
        logger.warning("⚠️ 此方法已废弃，请使用 generate_tags_for_all_dimensions")
        if not self.is_available():
            return []
        
        if not unmatched_sentences:
            return []
        
        try:
            prompt = self._build_prompt_from_sentences(
                unmatched_sentences, dimension, needed_count, full_content, existing_tags
            )
            response = self._call_llm_api(prompt)
            generated_tags = self._parse_generated_tags(response)
            return generated_tags[:needed_count]
        except Exception as e:
            logger.error(f"自定义LLM标签生成失败: {str(e)}")
            return []
    
    def _build_prompt_for_all_dimensions(self, unmatched_sentences: List[str],
                                         dimensions_info: List[Dict[str, Any]],
                                         full_content: str = None) -> str:
        """构建一次性为所有维度生成标签的提示词"""
        
        dimension_descriptions = {
            "政治表现": "政治立场、政治觉悟、政治能力、党性修养等方面的表现",
            "作风特点": "工作作风、行为方式、态度特征、执行力等方面的特点", 
            "个性特点": "性格特征、个人特质、行为风格、人际交往等方面的特点",
            "品质特点": "能力素质、专业技能、综合素养、学习能力等方面的特点"
        }
        
        # 格式化未匹配的句子
        unmatched_text = "\n".join([f"  • {s}" for s in unmatched_sentences])
        
        # 格式化完整会议记录（如果提供）
        full_content_text = ""
        if full_content:
            full_sentences = re.split(r'[，,。！？；\n]+', full_content)
            full_sentences = [s.strip() for s in full_sentences if s.strip() and len(s.strip()) >= 3]
            full_content_text = "\n".join([f"  • {s}" for s in full_sentences])
        
        # 构建所有维度的要求
        dimensions_requirements = []
        for dim_info in dimensions_info:
            dimension = dim_info["dimension"]
            needed_count = dim_info["needed_count"]
            existing_tags = dim_info.get("existing_tags", [])
            
            existing_info = ""
            if existing_tags:
                existing_info = f"（已有标签：{', '.join(existing_tags)}）"
            
            dimensions_requirements.append(
                f"{dimension}维度：需要{needed_count}个标签{existing_info}\n"
                f"  维度说明：{dimension_descriptions.get(dimension, '')}"
            )
        
        dimensions_text = "\n\n".join(dimensions_requirements)
        
        prompt = f"""请从以下内容中为所有维度一次性提取评价短语作为标签。

【第一部分：未匹配出标签的句子】（标签库未能匹配出标签的句子，需要AI重点处理）：
{unmatched_text}

【第二部分：完整会议记录】（提供上下文参考，帮助理解整体评价）：
{full_content_text if full_content_text else "（未提供完整内容）"}

【需要生成的标签维度】：
{dimensions_text}

⚠️ 严格提取要求：
1. **综合完整会议记录,从未匹配出标签的句子中提取评价被推荐人的标签**
2. **如果句子中没有明确的评价词汇，则跳过该句子**
3. 去掉"该同志"、"该干部"、"他"、"她"等主语，只保留评价部分
4. 保持评价短语的完整性，长度4-8个字
5. 确保提取的短语与对应维度明确相关
6. 避免与已有标签重复
7. 句子太模糊或抽象（如"品质好"、"还不错"）时，不要强行提取

✅ 正确提取示例：
  原句："该同志政治立场坚定" → 提取："政治立场坚定" ✅
  原句："工作认真负责态度端正" → 提取："工作认真负责" ✅
  原句："具有较强的组织能力" → 提取："组织能力强" ✅

请只返回提取的{needed_count}个短语，用逗号分隔，不要其他说明：
"""
        
        return prompt
    
    def _parse_tags_by_dimension(self, response: str, dimensions_info: List[Dict[str, Any]]) -> Dict[str, List[str]]:
        """解析AI返回的标签，按维度分类"""
        result = {}
        
        # 初始化所有维度的结果
        for dim_info in dimensions_info:
            result[dim_info["dimension"]] = []
        
        if not response:
            return result
        
        # 按行分割
        lines = response.strip().split('\n')
        
        for line in lines:
            line = line.strip()
            if not line or '：' not in line and ':' not in line:
                continue
            
            # 支持中文冒号和英文冒号
            if '：' in line:
                parts = line.split('：', 1)
            else:
                parts = line.split(':', 1)
            
            if len(parts) != 2:
                continue
            
            dimension = parts[0].strip()
            tags_str = parts[1].strip()
            
            # 解析标签
            tags = self._parse_generated_tags(tags_str)
            
            if dimension in result:
                result[dimension].extend(tags)
            else:
                logger.warning(f"未知维度: {dimension}")
        
        return result
    
    def _build_prompt_from_sentences(self, unmatched_sentences: List[str], dimension: str, 
                                    needed_count: int, full_content: str = None,
                                    existing_tags: List[str] = None) -> str:
        """构建提示词 - 同时包含未匹配句子和完整会议记录"""
        
        dimension_descriptions = {
            "政治表现": "政治立场、政治觉悟、政治能力、党性修养等方面的表现",
            "作风特点": "工作作风、行为方式、态度特征、执行力等方面的特点", 
            "个性特点": "性格特征、个人特质、行为风格、人际交往等方面的特点",
            "品质特点": "能力素质、专业技能、综合素养、学习能力等方面的特点"
        }
        
        existing_info = ""
        if existing_tags:
            existing_info = f"\n已有标签：{', '.join(existing_tags)}"
        
        # 格式化未匹配的句子
        unmatched_text = "\n".join([f"  • {s}" for s in unmatched_sentences])
        
        # 格式化完整会议记录（如果提供）
        full_content_text = ""
        if full_content:
            # 分割完整内容为句子
            full_sentences = re.split(r'[，,。！？；\n]+', full_content)
            full_sentences = [s.strip() for s in full_sentences if s.strip() and len(s.strip()) >= 3]
            full_content_text = "\n".join([f"  • {s}" for s in full_sentences])
        
        prompt = f"""请从以下内容中提取最多{needed_count}个关于"{dimension}"维度的评价短语作为标签。

维度说明：{dimension_descriptions.get(dimension, '')}

【第一部分：未匹配出标签的句子】（标签库未能匹配出标签的句子，需要AI重点处理）：
{unmatched_text}

【第二部分：完整会议记录】（提供上下文参考，帮助理解整体评价）：
{full_content_text if full_content_text else "（未提供完整内容）"}
{existing_info}

⚠️ 严格提取要求：
1. **综合完整会议记录,从未匹配出标签的句子中提取评价被推荐人的标签**
2. **如果句子中没有明确的评价词汇，则跳过该句子**
3. 去掉"该同志"、"该干部"、"他"、"她"等主语，只保留评价部分
4. 保持评价短语的完整性，长度4-8个字
5. 确保提取的短语与{dimension}维度明确相关
6. 避免与已有标签重复
7. 句子太模糊或抽象（如"品质好"、"还不错"）时，不要强行提取

✅ 正确提取示例：
  原句："该同志政治立场坚定" → 提取："政治立场坚定" ✅ （直接从原文提取）
  原句："工作认真负责态度端正" → 提取："工作认真负责" ✅ （原文中有明确词汇）
  原句："具有较强的组织能力" → 提取："组织能力强" ✅ （提取核心评价）

❌ 错误提取示例：
  原句："品质好" → 提取："工作认真负责" ❌ （原文中没有这个词，是推测）
  原句："没听说有问题" → 提取："廉洁自律" ❌ （推测出来的，不是原文）

如果可以提取到{needed_count}个标签，请返回提取的短语，用逗号分隔；
如果只能提取到部分或无法提取，请只返回能提取的，不要凑数：
"""
        
        return prompt
    
    def _call_llm_api(self, prompt: str) -> str:
        """调用自定义LLM API"""
        try:
            if not self.is_available():
                logger.error("自定义LLM客户端不可用")
                return ""
            
            # 构建消息格式
            full_prompt = f"你是一个专业的政务人员评价标签生成助手。请严格按照要求从原文中提取评价短语。\n\n{prompt}"
            messages = [
                {"role": "user", "content": full_prompt}
            ]
            
            # 打印输入AI的完整内容（整个prompt）
            logger.info("="*80)
            logger.info("📥 输入LLM的内容:")
            logger.info(full_prompt)
            logger.info("="*80)
            
            # 调用chat方法
            response_content = self.llm_client.chat(
                messages=messages,
                temperature=0.01,
                max_tokens=8000,
                top_p=1,
                frequency_penalty=0.01,
                presence_penalty=0.01
            )
            
            # 打印AI输出的完整内容
            logger.info("="*80)
            logger.info("📤LLM生成的内容:")
            logger.info(response_content)
            logger.info("="*80)
            
            return response_content
            
        except Exception as e:
            logger.error(f"自定义LLM API调用异常: {str(e)}")
            logger.error(f"   详细错误: {traceback.format_exc()}")
            return ""
    
    def _parse_generated_tags(self, response: str) -> List[str]:
        """解析生成的标签 - 提取模式优化"""
        if not response:
            return []
            
        # 清理响应文本
        response = response.strip()
        
        # 按逗号分割
        tags = [tag.strip() for tag in response.split(',')]
        
        # 过滤和清理标签
        cleaned_tags = []
        for tag in tags:
            # 移除引号和其他符号
            tag = re.sub(r'["""\'。、]', '', tag).strip()
            
            # 移除可能残留的主语
            tag = re.sub(r'^(该同志|该干部|他|她|其|同志)', '', tag).strip()
            
            # 移除序号（如果AI返回了序号）
            tag = re.sub(r'^\d+[\.\、]', '', tag).strip()
            
            # 移除多余的空格
            tag = ' '.join(tag.split())
            
            # 过滤长度和内容（放宽到10个字，因为提取的短语可能较长）
            if 3 <= len(tag) <= 10 and tag:
                cleaned_tags.append(tag)
        
        return cleaned_tags

# ==================== 核心分析系统 ====================

class SimpleAnalysisSystem:
    """简化版文本分析系统"""
    
    def __init__(self):
        self.encoder = None
        self.tag_dimensions = {
            "政治表现": [],
            "作风特点": [],
            "个性特点": [],
            "品质特点": [],
            "高频词汇": []
        }
        self.tag_vectors = {}
        self.tag_metadata = []
        
        # 初始化组件
        if Config.USE_FAISS:
            self.vector_store = None
        else:
            self.vector_store = None
        
        self.frequency_analyzer = FrequencyAnalyzer()
        self.ai_generator = AITagGenerator()
        
        #修改时间(20251225) - 添加句子向量缓存，避免重复编码
        self._sentence_cache = {}  # {content_hash: (sentences, sentence_vectors)}
        self._cache_max_size = 100  # 最多缓存100个内容
        #修改结束(20251225)
        
        logger.info("简化版文本分析系统初始化完成")
    
    def initialize_model(self):
        """初始化模型"""
        logger.info("初始化文本编码器...")
        self.encoder = TextEncoder()
        
        # FAISS将在标签库加载后初始化（因为需要确定向量维度）
        logger.info("编码器初始化完成")
    
    def load_tag_library(self, file_path: str = None):
        """加载标签库"""
        file_path = file_path or Config.TAG_LIBRARY_PATH
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"标签库文件不存在: {file_path}")
        
        logger.info(f"加载标签库: {file_path}")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            if file_path.endswith('.json'):
                import json
                tag_data = json.load(f)
                self._parse_json_tag_library(tag_data)
            else:
                content = f.read()
                self._parse_tag_content(content)
        
        # 向量化所有标签
        self._vectorize_tags()
        
        logger.info(f"标签库加载完成，共 {len(self.tag_metadata)} 个标签")
    
    def _parse_json_tag_library(self, tag_data: dict) -> None:
        """解析JSON格式的标签库"""
        dimensions = tag_data.get("dimensions", {})
        
        for dimension_name, dimension_info in dimensions.items():
            tags = dimension_info.get("tags", [])
            tag_list = []
            
            for tag_info in tags:
                if isinstance(tag_info, dict):
                    tag_name = tag_info.get("tag", "")
                    if tag_name:
                        tag_list.append(tag_name)
                elif isinstance(tag_info, str):
                    tag_list.append(tag_info)
            
            if dimension_name in self.tag_dimensions:
                self.tag_dimensions[dimension_name].extend(tag_list)
            else:
                # 处理可能的维度名称映射
                if "政治" in dimension_name:
                    self.tag_dimensions["政治表现"].extend(tag_list)
                elif "作风" in dimension_name or "工作" in dimension_name:
                    self.tag_dimensions["作风特点"].extend(tag_list)
                elif "个性" in dimension_name or "性格" in dimension_name:
                    self.tag_dimensions["个性特点"].extend(tag_list)
                elif "品质" in dimension_name or "能力" in dimension_name:
                    self.tag_dimensions["品质特点"].extend(tag_list)
    
    def _parse_tag_content(self, content: str) -> None:
        """解析标签库内容"""
        lines = content.strip().split('\n')
        
        for line in lines:
            if not line.strip():
                continue
            
            if '能力特点' in line:
                tags = self._extract_tags_from_line(line)
                self.tag_dimensions["品质特点"].extend(tags)
            elif '工作作风' in line:
                tags = self._extract_tags_from_line(line)
                self.tag_dimensions["作风特点"].extend(tags)
            elif '性格特点' in line:
                tags = self._extract_tags_from_line(line)
                self.tag_dimensions["个性特点"].extend(tags)
    
    def _extract_tags_from_line(self, line: str) -> List[str]:
        """从行中提取标签"""
        if '\t' in line:
            content = line.split('\t', 1)[1]
        else:
            content = line
        
        tags = re.split(r'[、，,]', content)
        return [tag.strip() for tag in tags if tag.strip()]
    
    def _vectorize_tags(self) -> None:
        """向量化所有标签"""
        all_tags = []
        all_metadata = []
        
        # 收集所有标签
        for dimension, tags in self.tag_dimensions.items():
            for tag_idx, tag in enumerate(tags):
                all_tags.append(tag)
                
                metadata = {
                    "tag": tag,
                    "dimension": dimension,
                    "index": len(all_tags) - 1
                }
                
                all_metadata.append(metadata)
                self.tag_metadata.append(metadata)
        
        # 批量向量化
        if all_tags:
            vectors = self.encoder.encode(all_tags)
            
            # 初始化FAISS向量存储（现在维度已确定）
            if Config.USE_FAISS and self.vector_store is None:
                logger.info(f"初始化FAISS向量存储: 维度={self.encoder.dimension}")
                self.vector_store = FAISSVectorStore(
                    dimension=self.encoder.dimension,
                    cache_size=Config.FAISS_CACHE_SIZE,
                    persist_path=Config.FAISS_PERSIST_PATH
                )
            
            if Config.USE_FAISS and self.vector_store:
                # 使用FAISS存储
                ids = [f"{meta['dimension']}_{meta['index']}_{meta['tag']}" for meta in all_metadata]
                self.vector_store.add_vectors(vectors, all_metadata, ids)
            
            # 保持兼容性格式
            for i, metadata in enumerate(all_metadata):
                dimension = metadata["dimension"]
                if dimension not in self.tag_vectors:
                    self.tag_vectors[dimension] = []
                
                self.tag_vectors[dimension].append({
                    "tag": metadata["tag"],
                    "vector": vectors[i],
                    "index": i
                })
    
    def preprocess_text(self, text: str) -> str:
        """文本预处理"""
        text = re.sub(r'\s+', ' ', text.strip())
        text = re.sub(r'[^\u4e00-\u9fff\w\s，。！？；：、""''（）【】]', '', text)
        return text
    
    def split_into_sentences(self, text: str) -> List[str]:
        """将文本分割成句子 - 按逗号、顿号等标点分割"""
        # 使用逗号、顿号和其他标点符号分割句子
        # 添加顿号"、"以更好地分割并列内容（如：公正能力、责任心、廉洁自律）
        sentence_endings = r'[，,。！？；、]'
        sentences = re.split(sentence_endings, text)
        
        # 清理和过滤句子
        cleaned_sentences = []
        for sentence in sentences:
            sentence = sentence.strip()
            # 降低最小长度要求，因为按逗号分割后句子会更短
            if len(sentence) >= 3:  # 至少3个字符
                cleaned_sentences.append(sentence)
        
        # 如果没有找到句子分割符，将整个文本作为一个句子
        if not cleaned_sentences:
            cleaned_sentences = [text.strip()]
        
        return cleaned_sentences
    
    def calculate_max_sentence_similarity(self, tag_vector: np.ndarray, content_text: str) -> float:
        """计算标签与内容中所有句子的最大相似度"""
        try:
            #修改时间(20251225) - 使用缓存避免重复分割和编码句子
            # 计算内容哈希值用作缓存键
            content_hash = hashlib.md5(content_text.encode('utf-8')).hexdigest()
            
            # 检查缓存
            if content_hash in self._sentence_cache:
                sentences, sentence_vectors = self._sentence_cache[content_hash]
            else:
                # 分割句子
                sentences = self.split_into_sentences(content_text)
                
                if not sentences:
                    return 0.0
                
                # 对所有句子进行向量化
                sentence_vectors = self.encoder.encode(sentences)
                
                # 添加到缓存（LRU策略：如果缓存满了，删除最旧的）
                if len(self._sentence_cache) >= self._cache_max_size:
                    # 删除第一个（最旧的）缓存项
                    first_key = next(iter(self._sentence_cache))
                    del self._sentence_cache[first_key]
                
                self._sentence_cache[content_hash] = (sentences, sentence_vectors)
            #修改结束(20251225)
            
            #注释掉原代码(20251225)
            # # 分割句子
            # sentences = self.split_into_sentences(content_text)
            # 
            # if not sentences:
            #     return 0.0
            # 
            # # 对所有句子进行向量化
            # sentence_vectors = self.encoder.encode(sentences)
            #注释结束(20251225)
            
            # 计算每个句子与标签的相似度
            max_similarity = 0.0
            for sentence_vector in sentence_vectors:
                similarity = cosine_similarity(
                    tag_vector.reshape(1, -1),
                    sentence_vector.reshape(1, -1)
                )[0][0]
                max_similarity = max(max_similarity, similarity)
            
            return float(max_similarity)
            
        except Exception as e:
            logger.warning(f"计算句子相似度失败: {str(e)}")
            # 回退到原始方法：使用整个内容向量
            try:
                content_vector = self.encoder.encode([content_text])[0]
                similarity = cosine_similarity(
                    tag_vector.reshape(1, -1),
                    content_vector.reshape(1, -1)
                )[0][0]
                return float(similarity)
            except:
                return 0.0
    
    def extract_keywords(self, text: str, top_k: int = 10) -> List[str]:
        """提取关键词"""
        words = jieba.lcut(text)
        stop_words = {'的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好', '自己', '这'}
        
        filtered_words = [word for word in words if len(word) > 1 and word not in stop_words]
        
        word_freq = {}
        for word in filtered_words:
            word_freq[word] = word_freq.get(word, 0) + 1
        
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        return [word[0] for word in sorted_words[:top_k]]
    
    def get_adaptive_threshold(self, match_type: str = "semantic") -> float:
        """基于用户要求的动态阈值计算 - 标准阈值0.6"""
        if self.encoder.use_transformers:
            # Transformers模式：统一使用0.6作为标准阈值
            if match_type == "direct_match":
                return Config.TRANSFORMERS_THRESHOLDS["direct_match_limit"]  # 0.9上限
            else:
                return Config.TRANSFORMERS_THRESHOLDS["semantic_match"]      # 0.6标准
        else:
            # TF-IDF模式：适当降低但尽量接近0.6
            if match_type == "exact_match":
                return Config.TFIDF_THRESHOLDS["exact_match"]     # 0.85
            elif match_type == "partial_match":
                return Config.TFIDF_THRESHOLDS["partial_match"]   # 0.45（接近0.6）
            elif match_type == "synonym":
                # 同义词匹配也提升到接近标准
                return Config.TFIDF_THRESHOLDS["partial_match"]   # 0.45
            else:
                return Config.TFIDF_THRESHOLDS["partial_match"]   # 0.45默认
    
    def calculate_match_type(self, tag: str, content: str) -> str:
        """判断匹配类型以选择合适阈值"""
        if tag in content:
            return "exact_match"
        
        # 检查同义词匹配
        tag_words = set(jieba.lcut(tag))
        content_words = set(jieba.lcut(content))
        
        if self.encoder.use_transformers:
            # Transformers可以处理语义
            if len(tag_words & content_words) > 0:
                return "context"
            return "semantic"
        else:
            # TF-IDF只能词汇匹配
            if len(tag_words & content_words) > len(tag_words) * 0.5:
                return "partial_match"
            
            # 检查同义词
            for word in tag_words:
                if word in self.encoder.synonym_dict:
                    synonyms = set(self.encoder.synonym_dict[word])
                    if synonyms & content_words:
                        return "synonym"
            
            return "partial_match"

    def find_similar_tags(self, content_vector: np.ndarray, top_k_per_dimension: int = 3, similarity_threshold: float = 0.3) -> Tuple[Dict[str, List[Dict[str, Any]]], List[str]]:
        """查找相似标签 - 严格按相似度过滤，按维度上限截断，并返回未匹配的句子"""
        results = {}
        
        # 获取原始内容用于匹配类型判断和句子相似度计算
        content_text = getattr(self, '_current_content', '')
        
        # 分割句子并记录匹配情况
        sentences = self.split_into_sentences(content_text)
        sentence_matched = {i: False for i in range(len(sentences))}  # 记录每个句子是否被匹配
        
        for dimension, tag_vectors in self.tag_vectors.items():
            if not tag_vectors:
                results[dimension] = []
                continue
            
            # 获取该维度的上限（不再使用统一的top_k_per_dimension）
            max_count = Config.DIMENSION_MAX_COUNTS.get(dimension, 10)
            
            similarities = []
            # ==============================================
            # 优化1：提前对所有句子批量编码（只编码1次，而非每个标签编码1次）
            # ==============================================
            sentence_vectors = self.encoder.encode(sentences)  # 移到标签循环外，仅执行1次
            if len(sentence_vectors) == 0:
                # 无有效句子向量，直接跳过该维度
                similarities = []
                continue

            # ==============================================
            # 优化2：提取所有标签向量，构建标签矩阵（批量计算相似度）
            # ==============================================
            # 提取标签向量、名称、索引（一次性构建矩阵）
            tag_vector_list = [tag_info["vector"] for tag_info in tag_vectors]
            tag_name_list = [tag_info["tag"] for tag_info in tag_vectors]
            tag_index_list = [tag_info["index"] for tag_info in tag_vectors]

            # 构建标签矩阵（shape: [标签数, 向量维度]），避免循环中逐个处理
            tag_matrix = np.vstack(tag_vector_list)  # 例如：100个标签 → (100, 768)
            sentence_matrix = np.vstack(sentence_vectors)  # 例如：20个句子 → (20, 768)

            # ==============================================
            # 优化3：矩阵化计算相似度（替代双层循环，numpy底层优化）
            # ==============================================
            # 计算所有标签与所有句子的相似度矩阵（shape: [标签数, 句子数]）
            # 余弦相似度公式：A·B / (||A|| * ||B||)，用矩阵运算批量计算
            tag_norms = np.linalg.norm(tag_matrix, axis=1, keepdims=True)  # 标签向量的模长（100, 1）
            sentence_norms = np.linalg.norm(sentence_matrix, axis=1, keepdims=True)  # 句子向量的模长（20, 1）
            dot_product = np.dot(tag_matrix, sentence_matrix.T)  # 点积（100, 20）
            similarity_matrix = dot_product / (tag_norms * sentence_norms.T + 1e-8)  # 避免除零（100, 20）

            # ==============================================
            # 遍历标签处理结果（仅1层循环，无嵌套）
            # ==============================================
            #修改时间(20251225) - 优化：批量计算匹配类型，避免重复分词
            # 预先批量分词，避免在循环中重复分词content_text
            content_words = set(jieba.lcut(content_text))
            
            # 批量计算所有标签的匹配类型
            match_types_cache = {}
            for tag_name in tag_name_list:
                tag_words = set(jieba.lcut(tag_name))
                
                if self.encoder.use_transformers:
                    # Transformers可以处理语义
                    if len(tag_words & content_words) > 0:
                        match_types_cache[tag_name] = "context"
                    else:
                        match_types_cache[tag_name] = "semantic"
                else:
                    # TF-IDF只能词汇匹配
                    if len(tag_words & content_words) > len(tag_words) * 0.5:
                        match_types_cache[tag_name] = "partial_match"
                    else:
                        # 检查同义词
                        has_synonym = False
                        for word in tag_words:
                            if word in self.encoder.synonym_dict:
                                synonyms = set(self.encoder.synonym_dict[word])
                                if synonyms & content_words:
                                    match_types_cache[tag_name] = "synonym"
                                    has_synonym = True
                                    break
                        if not has_synonym:
                            match_types_cache[tag_name] = "partial_match"
            #修改结束(20251225)
            
            for tag_idx in range(len(tag_vectors)):
                tag_name = tag_name_list[tag_idx]
                tag_info_index = tag_index_list[tag_idx]

                # 从相似度矩阵中直接获取该标签与所有句子的相似度，取最大值
                tag_similarities = similarity_matrix[tag_idx]  # 该标签与所有句子的相似度（20,）
                max_similarity = tag_similarities.max()  # 最大相似度（无需循环）
                matched_sentence_idx = int(tag_similarities.argmax())  # 最匹配句子的索引（无需循环）

                #修改时间(20251225) - 从预计算的缓存中获取匹配类型
                match_type = match_types_cache.get(tag_name, "semantic")
                #注释掉原代码(20251225)
                # # 以下逻辑保持不变（动态阈值、TF-IDF补偿、结果筛选）
                # match_type = self.calculate_match_type(tag_name, content_text)
                #注释结束(20251225)
                adaptive_threshold = self.get_adaptive_threshold(match_type)

                if not self.encoder.use_transformers:
                    if match_type == "exact_match":
                        max_similarity = min(max_similarity, 0.95)
                    elif match_type == "synonym":
                        max_similarity += Config.TFIDF_THRESHOLDS["synonym_boost"]
                    elif match_type == "partial_match":
                        max_similarity += Config.TFIDF_THRESHOLDS["word_order_penalty"]

                if max_similarity >= similarity_threshold:
                    if matched_sentence_idx >= 0:
                        sentence_matched[matched_sentence_idx] = True

                    similarities.append({
                        "tag": tag_name,
                        "similarity": float(min(max_similarity, 1.0)),
                        "index": tag_info_index,
                        "match_type": match_type,
                        "threshold_used": similarity_threshold,
                        "matched_sentence_idx": matched_sentence_idx
                    })
            
            # 排序：按相似度从高到低
            similarities.sort(key=lambda x: x["similarity"], reverse=True)
            # 直接使用排序之后的相似度列表，不进行去重按上限截取
            deduplicated_similarities = similarities[:max_count]
            # # 标签去重：移除相似度>0.7的重复标签
            # deduplicated_similarities = []
            # for sim in similarities:
            #     is_duplicate = False
            #     for existing in deduplicated_similarities:
            #         tag_similarity = self.encoder.check_tag_similarity(
            #             sim["tag"], existing["tag"]
            #         )
            #         if tag_similarity >= Config.TAG_DEDUPLICATION_THRESHOLD:
            #             # logger.info(f"检测到重复标签: '{sim['tag']}' vs '{existing['tag']}' (相似度: {tag_similarity:.3f})")
            #             is_duplicate = True
            #             break
            #
            #     if not is_duplicate:
            #         deduplicated_similarities.append(sim)
            #
            #     # 达到该维度上限就停止
            #     if len(deduplicated_similarities) >= max_count:
            #         break
            
            # 添加排名
            for i, sim in enumerate(deduplicated_similarities):
                sim["rank"] = i + 1
            
            logger.debug(f"{dimension}维度: 满足阈值{similarity_threshold}的标签{len(similarities)}个，去重后{len(deduplicated_similarities)}个（上限{max_count}）")
            results[dimension] = deduplicated_similarities
        
        # 收集未匹配的句子
        unmatched_sentences = [sentences[i] for i in range(len(sentences)) if not sentence_matched[i]]
        
        if unmatched_sentences:
            #logger.info(f"📊 句子匹配统计: 总句子{len(sentences)}个，已匹配{sum(sentence_matched.values())}个，未匹配{len(unmatched_sentences)}个")
            logger.debug(f"未匹配的句子: {unmatched_sentences}")
        
        return results, unmatched_sentences
    
    def validate_and_supplement_tags(self, results: Dict[str, List[Dict[str, Any]]], 
                                   content: str, unmatched_sentences: List[str], 
                                   similarity_threshold: float = 0.6) -> Dict[str, List[Dict[str, Any]]]:
        """验证标签数量并使用AI补充（AI标签也需满足相似度要求）- 优化版：一次性生成所有维度标签"""
        
        supplemented_results = {}
        
        # 收集所有已使用的标签名称（用于跨维度去重，高频词汇除外）
        # all_used_tags = set()
        # for dimension, tags in results.items():
        #     if dimension != "高频词汇":
        #         for tag in tags:
        #             all_used_tags.add(tag["tag"])
        
        # 收集需要AI补充的维度信息
        dimensions_need_ai = []
        for dimension, tags in results.items():
            max_count = Config.DIMENSION_MAX_COUNTS.get(dimension, 10)
            current_count = len(tags)
            if current_count < max_count and unmatched_sentences:
                needed_count = max_count - current_count
                existing_tag_names = [tag["tag"] for tag in tags]
                dimensions_need_ai.append({
                    "dimension": dimension,
                    "needed_count": needed_count,
                    "existing_tags": existing_tag_names,
                    "current_tags": tags
                })
        
        # 一次性生成所有维度的AI标签（只调用一次AI）
        all_ai_generated_tags = {}
        if dimensions_need_ai and self.ai_generator.is_available():
            logger.info("="*80)
            logger.info(f"需要补充的维度: {len(dimensions_need_ai)}个")
            logger.info(f"输入AI的未匹配句子（共{len(unmatched_sentences)}个，标签库未能匹配的内容）:")
            for i, sentence in enumerate(unmatched_sentences, 1):
                logger.info(f"  {i}. {sentence}")
            #logger.info(f"输入AI的完整会议记录（总体生成会议记录的句子，提供上下文参考）:")
            #logger.info(f"  {content[:2000]}...")  # 打印前2000字符
            #logger.info("="*80)
            
            # 一次性为所有维度生成AI标签（只调用一次AI)
            all_generated_tags = self.ai_generator.generate_tags_for_all_dimensions(
                unmatched_sentences, dimensions_need_ai, full_content=content
            )
            
            # 为每个维度验证AI生成标签的相似度（阈值0.7）
            for dim_info in dimensions_need_ai:
                dimension = dim_info["dimension"]
                generated_tags = all_generated_tags.get(dimension, [])
                
                if generated_tags:
                    #logger.info(f"{dimension}维度: AI生成了{len(generated_tags)}个标签，开始验证相似度（阈值≥0.7）")
                    validated_tags = self._validate_generated_tags(
                        generated_tags, unmatched_sentences, dimension, similarity_threshold=0.7
                    )
                    all_ai_generated_tags[dimension] = validated_tags
                    logger.info(f"{dimension}维度: 验证通过{len(validated_tags)}个标签（相似度≥0.7）")
                else:
                    logger.warning(f"{dimension}维度: AI未生成标签")
                    all_ai_generated_tags[dimension] = []
        
        #修改时间(20251225) - 优化：批量编码AI标签并使用多进程计算相似度
        # 第一步：收集所有需要计算相似度的AI标签
        ai_tag_tasks = []
        for dimension, tags in results.items():
            max_count = Config.DIMENSION_MAX_COUNTS.get(dimension, 10)
            if dimension in all_ai_generated_tags:
                validated_tags = all_ai_generated_tags[dimension]
                for tag_name in validated_tags:
                    if len(tags) < max_count:
                        ai_tag_tasks.append({
                            "dimension": dimension,
                            "tag_name": tag_name,
                            "current_count": len(tags)
                        })
        
        # 第二步：批量编码所有AI标签并计算相似度
        ai_tag_similarities = {}  # {(dimension, tag_name): similarity}
        
        if ai_tag_tasks:
            # 批量编码所有标签
            all_ai_tag_names = [task["tag_name"] for task in ai_tag_tasks]
            all_ai_tag_vectors = self.encoder.encode(all_ai_tag_names)
            
            # 准备句子向量（使用缓存）
            content_hash = hashlib.md5(content.encode('utf-8')).hexdigest()
            if content_hash in self._sentence_cache:
                sentences, sentence_vectors = self._sentence_cache[content_hash]
            else:
                sentences = self.split_into_sentences(content)
                sentence_vectors = self.encoder.encode(sentences)
                if len(self._sentence_cache) >= self._cache_max_size:
                    first_key = next(iter(self._sentence_cache))
                    del self._sentence_cache[first_key]
                self._sentence_cache[content_hash] = (sentences, sentence_vectors)
            
            # 使用多进程计算相似度（当AI标签数量>10时启用）
            if Config.USE_MULTIPROCESSING and len(ai_tag_tasks) > 10:
                similarity_tasks = []
                for i, task in enumerate(ai_tag_tasks):
                    similarity_tasks.append({
                        "tag_vector": all_ai_tag_vectors[i],
                        "sentence_vectors": sentence_vectors,
                        "dimension": task["dimension"],
                        "tag_name": task["tag_name"]
                    })
                
                with Pool(processes=Config.MAX_WORKERS) as pool:
                    similarity_results = pool.map(_calculate_sentence_similarity_worker, similarity_tasks)
                
                # 构建相似度字典
                for i, task in enumerate(ai_tag_tasks):
                    key = (task["dimension"], task["tag_name"])
                    ai_tag_similarities[key] = similarity_results[i]
            else:
                # 单进程处理（AI标签数量较少时）
                for i, task in enumerate(ai_tag_tasks):
                    tag_vector = all_ai_tag_vectors[i]
                    max_similarity = 0.0
                    for sentence_vector in sentence_vectors:
                        similarity = cosine_similarity(
                            tag_vector.reshape(1, -1),
                            sentence_vector.reshape(1, -1)
                        )[0][0]
                        max_similarity = max(max_similarity, similarity)
                    
                    key = (task["dimension"], task["tag_name"])
                    ai_tag_similarities[key] = float(max_similarity)
        
        # 第三步：将AI标签添加到各维度
        for dimension, tags in results.items():
            max_count = Config.DIMENSION_MAX_COUNTS.get(dimension, 10)
            current_count = len(tags)
            
            added_count = 0
            if dimension in all_ai_generated_tags:
                validated_tags = all_ai_generated_tags[dimension]
                
                for tag_name in validated_tags:
                    if len(tags) >= max_count:
                        break
                    
                    # 从预计算的相似度字典中获取相似度
                    key = (dimension, tag_name)
                    actual_similarity = ai_tag_similarities.get(key, 0.0)
                    
                    tags.append({
                        "tag": tag_name,
                        "similarity": float(actual_similarity),
                        "index": -1,
                        "match_type": "ai_generated",
                        "threshold_used": 0.7,
                        "rank": current_count + added_count + 1,
                        "source": "ai"
                    })
                    
                    added_count += 1
                
                logger.info(f"{dimension}维度AI补充了{added_count}个标签（相似度≥0.7，已去重）")
        #修改结束(20251225)
        
        #注释掉原代码(20251225)
        # # 处理每个维度，添加AI生成的标签
        # for dimension, tags in results.items():
        #     # 获取该维度的上限
        #     max_count = Config.DIMENSION_MAX_COUNTS.get(dimension, 10)
        #     current_count = len(tags)
        #     
        #     # 如果该维度有AI生成的标签，添加它们
        #     added_count = 0
        #     if dimension in all_ai_generated_tags:
        #         validated_tags = all_ai_generated_tags[dimension]
        #         
        #         # 添加验证通过的标签（检查跨维度重复，高频词汇除外）
        #         for tag_name in validated_tags:
        #             # 检查跨维度重复（高频词汇除外）- 已注释：不检测重复标签
        #             # if dimension != "高频词汇" and tag_name in all_used_tags:
        #             #     logger.debug(f"跳过重复标签 '{tag_name}'（已在其他维度使用）")
        #             #     continue
        #             
        #             # 达到上限就停止
        #             if len(tags) >= max_count:
        #                 break
        #             
        #             # 计算与完整内容的最大句子相似度
        #             tag_vector = self.encoder.encode([tag_name])[0]
        #             actual_similarity = self.calculate_max_sentence_similarity(tag_vector, content)
        #             
        #             tags.append({
        #                 "tag": tag_name,
        #                 "similarity": float(actual_similarity),
        #                 "index": -1,  # AI生成标签的特殊标识
        #                 "match_type": "ai_generated",
        #                 "threshold_used": 0.7,  # AI标签验证阈值
        #                 "rank": current_count + added_count + 1,
        #                 "source": "ai"
        #             })
        #             
        #             # 更新已使用标签集合（高频词汇除外）
        #             # if dimension != "高频词汇":
        #             #     all_used_tags.add(tag_name)
        #             
        #             added_count += 1
        #         
        #         logger.info(f"{dimension}维度AI补充了{added_count}个标签（相似度≥0.7，已去重）")
        #注释结束(20251225)
            
            # 确保所有标签按相似度从高到低排序（包括标签库匹配和AI生成的）
            tags.sort(key=lambda x: x["similarity"], reverse=True)
            
            # 如果超过上限，按相似度排序后只保留top-k
            if len(tags) > max_count:
                logger.info(f"{dimension}维度标签数量({len(tags)})超过上限({max_count})，按相似度排序后保留top-{max_count}")
                tags = tags[:max_count]
                # 重新设置排名
                for i, tag in enumerate(tags):
                    tag["rank"] = i + 1
            
            logger.debug(f"{dimension}维度最终标签数量: {len(tags)}")
            supplemented_results[dimension] = tags
        
        # 最终跨维度去重（除了"高频词汇"）
        # 对每个维度，移除与其他维度重复的标签（保留相似度更高的）
        # 直接使用 supplemented_results，不进行跨维度去重

        # final_results = {}
        # all_final_tags = {}  # {tag_name: (dimension, similarity)}
        # 
        # for dimension, tags in supplemented_results.items():
        #     if dimension == "高频词汇":
        #         final_results[dimension] = tags
        #         continue
        #     
        #     deduplicated_tags = []
        #     for tag in tags:
        #         tag_name = tag["tag"]
        #         tag_similarity = tag["similarity"]
        #         
        #         if tag_name in all_final_tags:
        #             # 如果当前标签相似度更高，替换已使用的标签
        #             existing_dim, existing_sim = all_final_tags[tag_name]
        #             if tag_similarity > existing_sim:
        #                 # 移除旧标签
        #                 final_results[existing_dim] = [t for t in final_results[existing_dim] if t["tag"] != tag_name]
        #                 # 添加新标签
        #                 deduplicated_tags.append(tag)
        #                 all_final_tags[tag_name] = (dimension, tag_similarity)
        #                 logger.debug(f"{dimension}维度替换重复标签 '{tag_name}'（相似度 {tag_similarity:.3f} > {existing_sim:.3f}）")
        #             else:
        #                 logger.debug(f"{dimension}维度跳过重复标签 '{tag_name}'（已在{existing_dim}维度使用，相似度更高）")
        #         else:
        #             deduplicated_tags.append(tag)
        #             all_final_tags[tag_name] = (dimension, tag_similarity)
        #     
        #     final_results[dimension] = deduplicated_tags
        
        return supplemented_results
    
    def _validate_generated_tags(self, generated_tags: List[str], unmatched_sentences: List[str], 
                               dimension: str, similarity_threshold: float = 0.7) -> List[str]:
        """验证AI生成标签与未匹配句子的相似度（使用句子级别计算，与标签库匹配逻辑一致，支持多进程）"""
        validated_tags = []
        
        if not generated_tags or not unmatched_sentences:
            return validated_tags
        
        try:
            # 对未匹配句子进行向量化
            sentence_vectors = self.encoder.encode(unmatched_sentences)
            
            # 对生成的标签进行向量化
            tag_vectors = self.encoder.encode(generated_tags)
            
            # 使用多进程并行验证标签
            if Config.USE_MULTIPROCESSING and len(generated_tags) > 5:
                # 准备多进程参数
                validation_args = [
                    (tag, tag_vectors[i], sentence_vectors, unmatched_sentences, similarity_threshold)
                    for i, tag in enumerate(generated_tags)
                ]
                
                with Pool(processes=Config.MAX_WORKERS) as pool:
                    results = pool.map(_validate_tag_worker, validation_args)
                
                # 处理结果
                for result in results:
                    if result is not None:
                        tag, max_similarity, best_sentence = result
                        validated_tags.append(tag)
                        logger.info(f"AI标签 '{tag}' 相似度验证通过: {max_similarity:.3f} (阈值: {similarity_threshold}) | 最匹配句子: {best_sentence}")
            else:
                # 单进程处理（小批量或禁用多进程时）
                for i, tag in enumerate(generated_tags):
                    tag_vector = tag_vectors[i]
                    
                    # 计算标签与每个未匹配句子的相似度，取最大值（与标签库匹配逻辑一致）
                    max_similarity = 0.0
                    best_sentence = ""
                    
                    for j, sentence_vector in enumerate(sentence_vectors):
                        similarity = cosine_similarity(
                            tag_vector.reshape(1, -1),
                            sentence_vector.reshape(1, -1)
                        )[0][0]
                        
                        if similarity > max_similarity:
                            max_similarity = similarity
                            best_sentence = unmatched_sentences[j]
                    
                    # 使用用户指定的相似度阈值
                    if max_similarity >= similarity_threshold:
                        validated_tags.append(tag)
                        logger.info(f"AI标签 '{tag}' 相似度验证通过: {max_similarity:.3f} (阈值: {similarity_threshold}) | 最匹配句子: {best_sentence}")
                    else:
                        logger.warning(f"AI标签 '{tag}' 相似度不足: {max_similarity:.3f} < {similarity_threshold} | 最匹配句子: {best_sentence}")
            
        except Exception as e:
            logger.error(f"AI标签相似度验证失败: {str(e)}")
            # 验证失败时返回空列表（更安全）
            return []
        
        return validated_tags
    
    def analyze_text(self, content: str, top_k_per_dimension: int = 3, similarity_threshold: float = 0.6) -> Dict[str, Any]:
        """分析文本内容 - 使用句子与标签的相似度计算"""
        start_time = time.time()
        
        # 存储当前内容供动态阈值判断使用
        self._current_content = content
        
        # 预处理和向量化
        processed_content = self.preprocess_text(content)
        content_vector = self.encoder.encode([processed_content])[0]
        keywords = self.extract_keywords(processed_content)
        
        # 标签匹配（返回匹配结果和未匹配的句子）
        matched_results, unmatched_sentences = self.find_similar_tags(
            content_vector, top_k_per_dimension, similarity_threshold
        )
        
        # AI补充不足的标签（使用未匹配的句子）
        matched_results = self.validate_and_supplement_tags(
            matched_results, content, unmatched_sentences, similarity_threshold
        )
        
        # 高频词汇维度分析 - 基于句子相似度匹配
        high_frequency_tags = self.analyze_high_frequency_tags(content, similarity_threshold)
        matched_results["高频词汇"] = high_frequency_tags
        
        # 传统高频词汇分析（保留用于frequency_analysis字段）
        high_freq_words = self.frequency_analyzer.extract_high_frequency_words(content)
        
        # 语义匹配高频词汇与标签
        semantic_matches = self._match_words_to_tags(high_freq_words, similarity_threshold)
        
        # 格式化响应数据
        analysis_results = {}
        total_tags_analyzed = 0
        
        for dimension, tags in matched_results.items():
            total_tags_analyzed += len(tags)
            
            analysis_results[dimension] = {
                "dimension": dimension,
                "tags": tags,
                "total_matched": len(tags)
            }
        
        processing_time = time.time() - start_time
        
        # 输出最终标签的相似度详情（仅输出最终结果）
        self._log_final_tag_similarities(matched_results, content)
        
        # 转换为树形格式
        tree_tags = self._convert_to_tree_format(matched_results)
        
        return {
            "tags": tree_tags
        }
    
    def _log_final_tag_similarities(self, matched_results: Dict[str, List[Dict[str, Any]]], content: str):
        """输出最终标签与最匹配句子的相似度"""
        # 分割句子
        sentences = self.split_into_sentences(content)
        
        if not sentences:
            return
        
        logger.info(f"\n{'='*80}")
        logger.info(f"📊 最终输出标签匹配详情")
        logger.info(f"{'='*80}")
        
        #修改时间(20251225) - 优化：将句子编码移到循环外，批量编码标签，使用多进程
        # 一次性编码所有句子（移到循环外，避免重复编码）
        sentence_vectors = self.encoder.encode(sentences)
        
        # 收集所有标签信息
        all_tag_info = []
        for dimension in ["政治表现", "作风特点", "个性特点", "品质特点", "高频词汇"]:
            if dimension not in matched_results or not matched_results[dimension]:
                continue
            
            tags = matched_results[dimension]
            for tag_info in tags:
                all_tag_info.append({
                    "dimension": dimension,
                    "tag_name": tag_info["tag"],
                    "source": tag_info.get("source", "library")
                })
        
        # 批量编码所有标签（一次性编码，避免循环中逐个编码）
        if all_tag_info:
            all_tag_names = [info["tag_name"] for info in all_tag_info]
            tag_vectors = self.encoder.encode(all_tag_names)
            
            # 使用多进程计算相似度（当标签数量>20时启用）
            if Config.USE_MULTIPROCESSING and len(all_tag_info) > 20:
                tasks = []
                for i, tag_info in enumerate(all_tag_info):
                    tasks.append({
                        "tag_vector": tag_vectors[i],
                        "sentence_vectors": sentence_vectors,
                        "tag_name": tag_info["tag_name"],
                        "dimension": tag_info["dimension"],
                        "source": tag_info["source"]
                    })
                
                with Pool(processes=Config.MAX_WORKERS) as pool:
                    similarity_results = pool.map(_log_similarity_worker, tasks)
                
                # 按维度组织结果并输出
                results_by_dimension = {}
                for result in similarity_results:
                    dim = result["dimension"]
                    if dim not in results_by_dimension:
                        results_by_dimension[dim] = []
                    results_by_dimension[dim].append(result)
                
                # 按原始维度顺序输出
                for dimension in ["政治表现", "作风特点", "个性特点", "品质特点", "高频词汇"]:
                    if dimension in results_by_dimension:
                        results = results_by_dimension[dimension]
                        logger.info(f"\n【{dimension}】{len(results)} 个标签:")
                        
                        for result in results:
                            source_mark = " [AI生成]" if result["source"] == "ai" else ""
                            logger.info(f"  • 【{result['tag_name']}】{source_mark} → 相似度 {result['max_similarity']:.4f} | 句子: {sentences[result['max_sentence_idx']]}")
            else:
                # 单进程处理（标签数量较少时）
                result_idx = 0
                for dimension in ["政治表现", "作风特点", "个性特点", "品质特点", "高频词汇"]:
                    if dimension not in matched_results or not matched_results[dimension]:
                        continue
                    
                    tags = matched_results[dimension]
                    logger.info(f"\n【{dimension}】{len(tags)} 个标签:")
                    
                    for tag_info in tags:
                        tag_vector = tag_vectors[result_idx]
                        result_idx += 1
                        
                        # 找出最匹配的句子
                        max_sim = 0.0
                        max_sent_idx = 0
                        
                        for i, sentence_vector in enumerate(sentence_vectors):
                            similarity = cosine_similarity(
                                tag_vector.reshape(1, -1),
                                sentence_vector.reshape(1, -1)
                            )[0][0]
                            
                            if similarity > max_sim:
                                max_sim = similarity
                                max_sent_idx = i
                        
                        # 标注AI生成的标签
                        tag_source = tag_info.get("source", "library")
                        source_mark = " [AI生成]" if tag_source == "ai" else ""
                        
                        # 只输出标签和最匹配的句子
                        logger.info(f"  • 【{tag_info['tag']}】{source_mark} → 相似度 {max_sim:.4f} | 句子: {sentences[max_sent_idx]}")
        #修改结束(20251225)
        
        #注释掉原代码(20251225)
        # # 对每个维度的最终标签计算相似度
        # for dimension in ["政治表现", "作风特点", "个性特点", "品质特点", "高频词汇"]:
        #     if dimension not in matched_results or not matched_results[dimension]:
        #         continue
        #     
        #     tags = matched_results[dimension]
        #     logger.info(f"\n【{dimension}】{len(tags)} 个标签:")
        #     
        #     for tag_info in tags:
        #         tag_name = tag_info["tag"]
        #         overall_similarity = tag_info["similarity"]
        #         
        #         # 计算该标签与每个句子的相似度，找出最匹配的句子
        #         try:
        #             tag_vector = self.encoder.encode([tag_name])[0]
        #             sentence_vectors = self.encoder.encode(sentences)
        #             
        #             # 找出最匹配的句子
        #             max_sim = 0.0
        #             max_sent_idx = 0
        #             
        #             for i, sentence_vector in enumerate(sentence_vectors):
        #                 similarity = cosine_similarity(
        #                     tag_vector.reshape(1, -1),
        #                     sentence_vector.reshape(1, -1)
        #                 )[0][0]
        #                 
        #                 if similarity > max_sim:
        #                     max_sim = similarity
        #                     max_sent_idx = i
        #             
        #             # 标注AI生成的标签
        #             tag_source = tag_info.get("source", "library")
        #             source_mark = " [AI生成]" if tag_source == "ai" else ""
        #             
        #             # 只输出标签和最匹配的句子
        #             logger.info(f"  • 【{tag_name}】{source_mark} → 相似度 {max_sim:.4f} | 句子: {sentences[max_sent_idx]}")
        #         
        #         except Exception as e:
        #             logger.error(f"  • 【{tag_name}】 → 计算失败: {str(e)}")
        #注释结束(20251225)
        
        logger.info(f"\n{'='*80}\n")
    
    def _convert_to_tree_format(self, matched_results: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """将匹配结果转换为树形格式"""
        # 维度ID映射（按照用户要求的顺序）
        dimension_mapping = {
            "高频词汇": "1",
            "政治表现": "2",
            "作风特点": "3",
            "个性特点": "4",
            "品质特点": "5"
        }
        
        tree_tags = []
        
        # 按照指定顺序处理维度
        for dimension in ["高频词汇", "政治表现", "作风特点", "个性特点", "品质特点"]:
            if dimension in matched_results:
                dimension_id = dimension_mapping[dimension]
                tags = matched_results[dimension]
                
                # 构建children
                children = []
                for idx, tag_info in enumerate(tags):
                    child_id = f"{dimension_id}-{idx + 1}"
                    children.append({
                        "id": child_id,
                        "label": tag_info["tag"]
                    })
                
                # 构建维度节点
                tree_tags.append({
                    "id": dimension_id,
                    "label": dimension,
                    "children": children
                })
        
        return tree_tags
    
    def _match_words_to_tags(self, high_freq_words: List[Dict[str, Any]], similarity_threshold: float = 0.6) -> Dict[str, List[Dict[str, Any]]]:
        """将高频词汇与标签进行语义匹配"""
        semantic_matches = defaultdict(list)
        
        if not high_freq_words:
            return dict(semantic_matches)
        
        # 提取词汇文本
        words = [word_info['word'] for word_info in high_freq_words]
        
        # 词汇向量化
        word_vectors = self.encoder.encode(words)
        
        #修改时间(20251225) - 优化：使用多进程并行处理词汇与维度的匹配
        # 准备所有匹配任务（词汇×维度）
        matching_tasks = []
        for dimension, tag_vectors in self.tag_vectors.items():
            if not tag_vectors:
                continue
            
            for word_idx, (word_info, word_vector) in enumerate(zip(high_freq_words, word_vectors)):
                matching_tasks.append({
                    "dimension": dimension,
                    "word_info": word_info,
                    "word_vector": word_vector,
                    "tag_vectors": tag_vectors,
                    "similarity_threshold": similarity_threshold
                })
        
        # 使用多进程并行匹配（当任务数>30时启用）
        if Config.USE_MULTIPROCESSING and len(matching_tasks) > 30:
            with Pool(processes=Config.MAX_WORKERS) as pool:
                results = pool.map(_match_word_to_dimension_worker, matching_tasks)
            
            # 组织结果
            for result_list in results:
                for result in result_list:
                    semantic_matches[result['dimension']].append({
                        'word': result['word'],
                        'tag': result['tag'],
                        'similarity': result['similarity'],
                        'rank': result['rank']
                    })
        else:
            # 单进程处理（任务数较少时）
            for task in matching_tasks:
                results = _match_word_to_dimension_worker(task)
                for result in results:
                    semantic_matches[result['dimension']].append({
                        'word': result['word'],
                        'tag': result['tag'],
                        'similarity': result['similarity'],
                        'rank': result['rank']
                    })
        #修改结束(20251225)
        
        #注释掉原代码(20251225)
        # # 与每个维度的标签进行匹配
        # for dimension, tag_vectors in self.tag_vectors.items():
        #     if not tag_vectors:
        #         continue
        #     
        #     for word_idx, (word_info, word_vector) in enumerate(zip(high_freq_words, word_vectors)):
        #         best_similarity = 0
        #         best_tag = None
        #         
        #         for tag_info in tag_vectors:
        #             similarity = cosine_similarity(
        #                 word_vector.reshape(1, -1),
        #                 tag_info["vector"].reshape(1, -1)
        #             )[0][0]
        #             
        #             if similarity > best_similarity and similarity >= similarity_threshold:
        #                 best_similarity = similarity
        #                 best_tag = tag_info["tag"]
        #         
        #         if best_tag:
        #             semantic_matches[dimension].append({
        #                 'word': word_info['word'],
        #                 'tag': best_tag,
        #                 'similarity': float(best_similarity),
        #                 'rank': word_info['rank']
        #             })
        #注释结束(20251225)
        
        return dict(semantic_matches)
    
    def analyze_high_frequency_tags(self, content: str, similarity_threshold: float = 0.6) -> List[Dict[str, Any]]:
        """基于句子相似度匹配分析高频标签 - 优化版（聚类去重）"""
        try:
            # 分割句子
            sentences = self.split_into_sentences(content)
            if not sentences:
                return []
            
            # 对所有句子进行向量化
            sentence_vectors = self.encoder.encode(sentences)
            
            # 第一步：收集所有匹配的标签（使用多进程加速）
            matched_tags = []
            
            # 准备所有需要计算的相似度任务
            similarity_tasks = []
            for sentence_idx, sentence_vector in enumerate(sentence_vectors):
                for dimension, tag_vectors in self.tag_vectors.items():
                    if dimension == "高频词汇":  # 跳过高频词汇维度本身
                        continue
                    for tag_info in tag_vectors:
                        similarity_tasks.append({
                            "sentence_idx": sentence_idx,
                            "sentence_vector": sentence_vector,
                            "tag_name": tag_info["tag"],
                            "tag_vector": tag_info["vector"],
#修改时间(20251225)     
#                        "dimension": dimension
                            "dimension": dimension,
                            "threshold": similarity_threshold  # 添加阈值参数
                        })
                        #修改结束(20251225)                        
            # 使用多进程并行计算相似度
            if Config.USE_MULTIPROCESSING and len(similarity_tasks) > 50:
#修改时间(20251225)                
                # def _calculate_match_worker(task):
                #     """计算匹配的工作函数"""
                #     similarity = cosine_similarity(
                #         task["sentence_vector"].reshape(1, -1),
                #         task["tag_vector"].reshape(1, -1)
                #     )[0][0]
                    
                #     if similarity >= similarity_threshold:
                #         return {
                #             "tag": task["tag_name"],
                #             "vector": task["tag_vector"],
                #             "similarity": similarity,
                #             "dimension": task["dimension"],
                #             "sentence_idx": task["sentence_idx"]
                #         }
                #     return None
 #(修改结束 20251225)              
                with Pool(processes=Config.MAX_WORKERS) as pool:
                    results = pool.map(_calculate_match_worker, similarity_tasks)
                
                # 过滤None结果
                matched_tags = [r for r in results if r is not None]
            else:
                # 单进程处理（小批量或禁用多进程时）
                for task in similarity_tasks:
                    similarity = cosine_similarity(
                        task["sentence_vector"].reshape(1, -1),
                        task["tag_vector"].reshape(1, -1)
                    )[0][0]
                    
                    if similarity >= similarity_threshold:
                        matched_tags.append({
                            "tag": task["tag_name"],
                            "vector": task["tag_vector"],
                            "similarity": similarity,
                            "dimension": task["dimension"],
                            "sentence_idx": task["sentence_idx"]
                        })
            
            if not matched_tags:
                return []
            
            # 第二步：标签聚类去重（避免"工作认真负责"和"认真负责"重复统计）
            dedup_threshold = 0.85  # 相似度超过85%认为是重复标签
            tag_clusters = self._cluster_similar_tags(matched_tags, dedup_threshold)
            
            # 第三步：统计聚类频率并选择代表标签
            cluster_frequencies = defaultdict(int)
            cluster_representatives = {}
            cluster_metadata = {}
            
            for tag_info in matched_tags:
                cluster_id = self._find_tag_cluster(tag_info, tag_clusters, matched_tags)
                cluster_frequencies[cluster_id] += 1
                
                # 选择相似度最高的作为代表标签
                if (cluster_id not in cluster_representatives or 
                    tag_info["similarity"] > cluster_representatives[cluster_id]["similarity"]):
                    cluster_representatives[cluster_id] = tag_info
                    cluster_metadata[cluster_id] = {
                        "max_similarity": tag_info["similarity"],
                        "dimension": tag_info["dimension"],
                        "representative_tag": tag_info["tag"]
                    }
                else:
                    # 更新最高相似度
                    if tag_info["similarity"] > cluster_metadata[cluster_id]["max_similarity"]:
                        cluster_metadata[cluster_id]["max_similarity"] = tag_info["similarity"]
            
            # 第四步：按频率排序，选择TOP-4
            sorted_clusters = sorted(
                cluster_frequencies.items(), 
                key=lambda x: (x[1], cluster_metadata[x[0]]["max_similarity"]), 
                reverse=True
            )
            
            # 构建高频标签结果
            high_frequency_tags = []
            for i, (cluster_id, frequency) in enumerate(sorted_clusters[:4]):
                rep_tag = cluster_representatives[cluster_id]
                metadata = cluster_metadata[cluster_id]
                
                # 计算该聚类中的唯一标签数量
                cluster_tags = [tag for tag in matched_tags if self._find_tag_cluster(tag, tag_clusters, matched_tags) == cluster_id]
                unique_tags = len(set(tag["tag"] for tag in cluster_tags))
                
                high_frequency_tags.append({
                    "tag": rep_tag["tag"],
                    "frequency": frequency,
                    "max_similarity": float(metadata["max_similarity"]),
                    "source_dimension": metadata["dimension"],
                    "rank": i + 1,
                    "match_rate": round(frequency / len(sentences), 3),
                    "similarity": float(metadata["max_similarity"]),
                    "index": -1,
                    "match_type": "clustered_frequency",
                    "threshold_used": similarity_threshold,
                    "cluster_size": unique_tags,  # 新增：聚类中的唯一标签数
                    "dedup_applied": unique_tags > 1  # 新增：是否应用了去重
                })
            
            logger.info(f"高频词汇聚类分析完成，从{len(sentences)}个句子中匹配到{len(matched_tags)}个标签，"
                       f"聚类为{len(tag_clusters)}个群组，选出TOP-4")
            
            return high_frequency_tags
            
        except Exception as e:
            logger.error(f"高频词汇分析失败: {str(e)}")
            return []
    
    def _cluster_similar_tags(self, tags: List[Dict], threshold: float) -> List[List[int]]:
        """对相似标签进行聚类（支持多进程）"""
        clusters = []
        used = set()
        
        # 使用多进程加速相似度计算
        if Config.USE_MULTIPROCESSING and len(tags) > 20:
            # 准备所有需要计算的相似度对
            similarity_tasks = []
            for i in range(len(tags)):
                for j in range(i + 1, len(tags)):
                    similarity_tasks.append((
                        i, j, 
                        tags[i]["vector"], 
                        tags[j]["vector"], 
                        threshold
                    ))
            
            # 并行计算所有相似度对
            with Pool(processes=Config.MAX_WORKERS) as pool:
                similarity_results = pool.map(_calculate_similarity_pair_worker, similarity_tasks)
            
            # 构建相似度图（邻接表）
            similarity_graph = defaultdict(set)
            for result in similarity_results:
                if result is not None:
                    i, j = result
                    similarity_graph[i].add(j)
                    similarity_graph[j].add(i)
            
            # 使用并查集或DFS进行聚类
            visited = set()
            for i in range(len(tags)):
                if i in visited or i in used:
                    continue
                
                # DFS找到所有连通的标签
                cluster = []
                stack = [i]
                visited.add(i)
                
                while stack:
                    node = stack.pop()
                    cluster.append(node)
                    used.add(node)
                    
                    for neighbor in similarity_graph.get(node, set()):
                        if neighbor not in visited:
                            visited.add(neighbor)
                            stack.append(neighbor)
                
                if cluster:
                    clusters.append(cluster)
        else:
            # 单进程处理（小批量或禁用多进程时）
            for i, tag1 in enumerate(tags):
                if i in used:
                    continue
                
                cluster = [i]
                used.add(i)
                
                for j, tag2 in enumerate(tags[i+1:], i+1):
                    if j in used:
                        continue
                    
                    # 计算标签向量相似度
                    similarity = cosine_similarity(
                        tag1["vector"].reshape(1, -1),
                        tag2["vector"].reshape(1, -1)
                    )[0][0]
                    
                    if similarity >= threshold:
                        cluster.append(j)
                        used.add(j)
                
                clusters.append(cluster)
        
        return clusters
    
    def _find_tag_cluster(self, tag_info: Dict, clusters: List[List[int]], matched_tags: List[Dict]) -> int:
        """找到标签所属的聚类ID"""
        # 找到当前标签在matched_tags中的索引
        current_tag_idx = -1
        for idx, tag in enumerate(matched_tags):
            if (tag["tag"] == tag_info["tag"] and 
                tag["dimension"] == tag_info["dimension"] and
                abs(tag["similarity"] - tag_info["similarity"]) < 0.001):
                current_tag_idx = idx
                break
        
        if current_tag_idx == -1:
            # 如果没找到，返回基于hash的聚类ID
            return hash(tag_info["tag"]) % 1000
        
        # 寻找包含当前标签的聚类
        for cluster_idx, cluster in enumerate(clusters):
            if current_tag_idx in cluster:
                return cluster_idx
        
        # 如果没找到，返回基于hash的聚类ID
        return hash(tag_info["tag"]) % 1000
    
    def save_vector_store(self) -> bool:
        """保存向量存储"""
        if Config.USE_FAISS and self.vector_store:
            try:
                self.vector_store.save()
                return True
            except Exception as e:
                logger.error(f"保存向量存储失败: {str(e)}")
                return False
        return False
    
    def load_vector_store(self) -> bool:
        """加载向量存储"""
        if Config.USE_FAISS and self.vector_store:
            try:
                return self.vector_store.load()
            except Exception as e:
                logger.error(f"加载向量存储失败: {str(e)}")
                return False
        return False
    
    def get_system_stats(self) -> Dict[str, Any]:
        """获取系统统计信息"""
        stats = {
            "total_tags": len(self.tag_metadata),
            "storage_type": "FAISS" if Config.USE_FAISS else "Memory",
            "vector_dimension": self.encoder.dimension if self.encoder else 0,
            "encoder_type": "transformers" if (self.encoder and self.encoder.use_transformers) else "tfidf",
            "dimensions": {}
        }
        
        for dimension, tags in self.tag_dimensions.items():
            stats["dimensions"][dimension] = {
                "count": len(tags),
                "tags": tags[:3]  # 只显示前3个标签
            }
        
        if Config.USE_FAISS and self.vector_store:
            stats["vector_store_stats"] = self.vector_store.get_stats()
        
        return stats

# ==================== 全局变量 ====================

# 全局分析系统实例
analysis_system = None

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 禁用 jieba 的 DEBUG 日志（减少日志输出，提升性能）
logging.getLogger('jieba').setLevel(logging.WARNING)

# ==================== FastAPI应用 ====================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    global analysis_system
    
    # 启动时初始化
    logger.info("初始化政务文本分析系统...")
    
    try:
        analysis_system = SimpleAnalysisSystem()
        analysis_system.initialize_model()
        
        # 尝试加载已保存的向量存储
        if Config.USE_FAISS:
            logger.info("尝试加载已保存的FAISS索引...")
            if not analysis_system.load_vector_store():
                logger.info("未找到已保存的索引，重新加载标签库...")
                analysis_system.load_tag_library()
                analysis_system.save_vector_store()
        else:
            analysis_system.load_tag_library()
        
        logger.info("系统初始化完成")
        
    except Exception as e:
        logger.error(f"系统初始化失败: {str(e)}")
        raise
    
    yield
    
    # 关闭时清理
    logger.info("清理资源...")

# 创建FastAPI应用
app = FastAPI(
    title="政务文本分析系统 - 简化版",
    description="基于FAISS+原生Transformers的文本标签分析系统（解决依赖冲突）",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# 添加CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== API路由 ====================

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """全局异常处理器"""
    logger.error(f"未处理的异常: {str(exc)}")
    logger.error(traceback.format_exc())
    
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "message": "内部服务器错误",
            "error_code": "INTERNAL_SERVER_ERROR",
            "details": {"error": str(exc)}
        }
    )

@app.get("/")
async def root():
    """根路径信息"""
    return {
        "message": "政务文本分析系统 - 简化版",
        "version": "1.0.0",
        "storage": "FAISS" if Config.USE_FAISS else "Memory",
        "encoder": "transformers" if TRANSFORMERS_AVAILABLE else "tfidf",
        "docs": "/docs",
        "status": "运行中"
    }

@app.get("/health")
async def health_check():
    """健康检查接口"""
    try:
        if analysis_system is None:
            return {
                "status": "异常",
                "message": "系统未初始化",
                "timestamp": datetime.now().isoformat()
            }
        
        model_status = {
            "analysis_system": "正常" if analysis_system else "未初始化",
            "vector_store": "FAISS" if Config.USE_FAISS else "Memory",
            "encoder_type": "transformers" if (analysis_system.encoder and analysis_system.encoder.use_transformers) else "tfidf"
        }
        
        overall_status = "正常"
        
        return {
            "status": overall_status,
            "timestamp": datetime.now().isoformat(),
            "version": "1.0.0",
            "model_status": model_status,
            "system_stats": analysis_system.get_system_stats() if analysis_system else {}
        }
    except Exception as e:
        logger.error(f"健康检查失败: {str(e)}")
        raise HTTPException(status_code=500, detail="健康检查失败")

@app.post("/")
async def analyze_structured_content(request: StructuredAnalysisRequest):
    """
    结构化谈话内容分析接口
    支持包含多个谈话者的结构化数据分析
    """
    start_time = time.time()
    
    try:
        if analysis_system is None:
            raise HTTPException(status_code=503, detail="系统未初始化")
        
        logger.info(f"开始结构化内容分析，类型: {request.type}, 谈话人数: {len(request.talkContent)}")
        
        # 合并所有谈话内容
        combined_content = ""
        
        for talk in request.talkContent:
            combined_content += f"{talk.name}: {talk.talkText} "
        
        # 执行文本分析
        analysis_result = analysis_system.analyze_text(
            content=combined_content,
            top_k_per_dimension=request.top_k_per_dimension,
            similarity_threshold=request.similarity_threshold
        )
        
        processing_time = time.time() - start_time
        logger.info(f"结构化分析完成，耗时: {processing_time:.3f}秒")
        
        # 直接返回标签树形结构（去掉额外字段）
        return analysis_result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"结构化分析时发生错误: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"结构化分析失败: {str(e)}")

@app.post("/analyze")
async def analyze_simple_content(request: Dict[str, Any] = Body(...)):
    """
    文本分析接口 - 支持两种格式：
    1. 简单格式: {"content": "文本内容", "top_k_per_dimension": 3, ...}
    2. 前端格式: {"name": "张三", "content": [...], "appointId": "...", ...}
    """
    try:
        if analysis_system is None:
            raise HTTPException(status_code=503, detail="系统未初始化")
        
        # 判断请求格式：如果包含 name 和 content 是列表，则为前端格式
        is_frontend_format = (
            "name" in request and 
            "content" in request and 
            isinstance(request.get("content"), list) and
            len(request.get("content", [])) > 0 and
            isinstance(request.get("content")[0], dict) and
            "result" in request.get("content")[0]
        )
        
        if is_frontend_format:
            # 前端格式处理
            logger.info(f"检测到前端格式请求: name={request.get('name')}, content数量={len(request.get('content', []))}")
            
            # 转换为前端请求模型进行验证
            frontend_request = FrontendAnalysisRequest(**request)
            
            # 合并所有谈话内容
            combined_content = ""
            for item in frontend_request.content:
                speaker_name = "未知"
                if item.speakerItem and isinstance(item.speakerItem, dict):
                    speaker_name = item.speakerItem.get("value", "未知")
                elif frontend_request.name:
                    speaker_name = frontend_request.name
                
                combined_content += f"{speaker_name}: {item.result} "
            
            # 获取参数
            top_k = frontend_request.top_k_per_dimension or 3
            threshold = frontend_request.similarity_threshold or 0.6
            
            logger.info(f"开始前端格式文本分析，合并后内容长度: {len(combined_content)}")
            
            # 执行分析
            analysis_result = analysis_system.analyze_text(
                content=combined_content,
                top_k_per_dimension=top_k,
                similarity_threshold=threshold
            )
            
            # 直接返回标签树形结构（去掉额外字段）
            return analysis_result
        else:
            # 简单格式处理
            simple_request = SimpleAnalysisRequest(**request)
            
            logger.info(f"开始简单文本分析，内容长度: {len(simple_request.content)}")
            
            analysis_result = analysis_system.analyze_text(
                content=simple_request.content,
                top_k_per_dimension=simple_request.top_k_per_dimension,
                similarity_threshold=simple_request.similarity_threshold
            )
            
            # 直接返回标签树形结构（去掉额外字段）
            return analysis_result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"分析时发生错误: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"文本分析失败: {str(e)}")

@app.get("/stats")
async def get_system_stats():
    """获取系统统计信息"""
    try:
        if analysis_system is None:
            raise HTTPException(status_code=503, detail="系统未初始化")
        
        stats = analysis_system.get_system_stats()
        return {
            "success": True,
            "message": "获取系统统计信息成功",
            "data": stats
        }
    except Exception as e:
        logger.error(f"获取系统统计信息失败: {str(e)}")
        raise HTTPException(status_code=500, detail=f"获取统计信息失败: {str(e)}")

@app.post("/cache/clear")
async def clear_cache():
    """清空缓存"""
    try:
        if analysis_system is None:
            raise HTTPException(status_code=503, detail="系统未初始化")
        
        if Config.USE_FAISS and analysis_system.vector_store:
            analysis_system.vector_store.clear_cache()
        
        return {
            "success": True,
            "message": "缓存清空完成"
        }
    except Exception as e:
        logger.error(f"清空缓存失败: {str(e)}")
        raise HTTPException(status_code=500, detail=f"清空缓存失败: {str(e)}")

# ==================== 主函数 ====================

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="政务文本分析系统 - 简化版")
    parser.add_argument("--port", type=int, default=Config.API_PORT, help="服务端口")
    parser.add_argument("--host", type=str, default=Config.API_HOST, help="服务主机")
    parser.add_argument("--workers", type=int, default=1, help="工作进程数")
    parser.add_argument("--reload", action="store_true", help="启用热重载")
    
    args = parser.parse_args()
    
    # 显示系统信息
    print("🎯 政务文本分析系统 - 简化版")
    print("=" * 50)
    print(f"模型: {Config.DEFAULT_MODEL}")
    print(f"存储: {'FAISS' if Config.USE_FAISS else 'Memory'}")
    print(f"编码器: {'transformers' if TRANSFORMERS_AVAILABLE else 'TF-IDF'}")
    print(f"标签库: {Config.TAG_LIBRARY_PATH}")
    print("=" * 50)
    print(f"🌐 服务地址: http://{args.host}:{args.port}")
    print(f"📚 API文档: http://{args.host}:{args.port}/docs")
    print(f"🔍 健康检查: http://{args.host}:{args.port}/health")
    print("=" * 50)
    
    # 启动服务
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        workers=args.workers,
        reload=args.reload,
        log_level="info"
    )

if __name__ == "__main__":
    main()
