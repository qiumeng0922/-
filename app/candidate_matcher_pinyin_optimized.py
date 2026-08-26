#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
候选人匹配模块 - 支持拼音相似度匹配（性能优化版）
用于从谈话内容中智能识别被推荐人（增强语音转文字场景的同音字匹配）

优化点：
1. ✅ 服务启动时预计算所有候选人姓名的拼音
2. ✅ 匹配时直接使用预计算的拼音，避免重复计算
3. ✅ 使用字典快速查找，提升匹配速度
"""

import os
import json
import re
import logging
import pickle
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# 尝试导入 pypinyin（用于拼音转换）
try:
    from pypinyin import lazy_pinyin, Style
    PINYIN_AVAILABLE = True
except ImportError:
    PINYIN_AVAILABLE = False
    print("⚠️  pypinyin 未安装，拼音匹配功能不可用")
    print("   安装方法: pip install pypinyin")

logger = logging.getLogger(__name__)


class CandidateMatcherWithPinyin:
    """候选人匹配器 - 支持拼音相似度匹配（性能优化版）"""
    
    def __init__(self, library_path: str = "./candidate_library.json", encoder=None, 
                 vectors_file: str = None):
        """
        初始化候选人匹配器
        
        Args:
            library_path: 候选人库文件路径
            encoder: 文本编码器（来自 tag.py 的 TextEncoder）
            vectors_file: 候选人向量保存文件路径（如果存在则直接加载，避免重新向量化）
                        如果为None，则使用与library_path相同的目录
        """
        self.library_path = library_path
        
        # 如果vectors_file未指定，使用与library_path相同的目录
        if vectors_file is None:
            # 获取library_path的绝对路径
            abs_library_path = os.path.abspath(library_path)
            library_dir = os.path.dirname(abs_library_path)
            # 如果目录为空（比如library_path是文件名），使用当前工作目录
            if not library_dir:
                library_dir = os.getcwd()
            vectors_file = os.path.join(library_dir, "candidate_vectors.pkl")
        
        # 确保使用绝对路径
        self.vectors_file = os.path.abspath(vectors_file)
        self.encoder = encoder
        self.candidates = []
        self.candidate_vectors = {}
        
        # 性能优化：预计算的拼音缓存
        self.candidate_pinyins = {}  # {candidate_id: {'name': '李明', 'pinyin': 'liming'}}
        self.pinyin_to_candidates = {}  # {'liming': ['李明', ...]} 快速反向查找
        
        # 加载候选人库
        self.load_candidate_library()
        
        # 如果 pypinyin 可用，预计算所有候选人的拼音（启动时一次性完成）
        if PINYIN_AVAILABLE:
            self.precompute_pinyins()
        
        # 如果提供了编码器，尝试加载已保存的向量（如果存在）
        if self.encoder:
            logger.info(f"🔍 检查候选人向量文件: {self.vectors_file}")
            logger.info(f"   文件是否存在: {os.path.exists(self.vectors_file)}")
            if not self.load_candidate_vectors():
                # 如果向量化失败，跳过向量化，仅使用精确匹配+拼音匹配(修改 20260408 17:50)
                logger.info("⏭️ 跳过候选人向量化，仅使用精确匹配+拼音匹配")
                # self.vectorize_candidates()
                # self.save_candidate_vectors()
                #(20260408 17:50 修改 结束)
    def load_candidate_library(self):
        """加载候选人库"""
        try:
            if not os.path.exists(self.library_path):
                logger.warning(f"候选人库文件不存在: {self.library_path}")
                return
            
            with open(self.library_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.candidates = data.get('candidates', [])
            
            logger.info(f"✅ 成功加载候选人库: {len(self.candidates)} 个候选人")
            for candidate in self.candidates:
                logger.debug(f"  - {candidate['name']} ({candidate.get('department', '')} - {candidate.get('position', '')})")
        
        except Exception as e:
            logger.error(f"加载候选人库失败: {e}")
            self.candidates = []
    
    def precompute_pinyins(self):
        """
        【性能优化】预计算所有候选人姓名的拼音
        在服务启动时一次性完成，避免匹配时重复计算
        """
        if not PINYIN_AVAILABLE:
            return
        
        logger.info("🚀 开始预计算候选人姓名拼音（性能优化）...")
        start_time = __import__('time').time()
        
        for idx, candidate in enumerate(self.candidates):
            candidate_id = candidate.get('id', str(idx))
            name = candidate['name']
            
            # 计算拼音（不带声调，更宽松匹配）
            pinyin_without_tone = ''.join(lazy_pinyin(name, style=Style.NORMAL))
            
            # 存储候选人的拼音
            self.candidate_pinyins[candidate_id] = {
                'name': name,
                'pinyin': pinyin_without_tone
            }
            
            # 建立拼音到候选人的反向索引（用于快速查找）
            if pinyin_without_tone not in self.pinyin_to_candidates:
                self.pinyin_to_candidates[pinyin_without_tone] = []
            self.pinyin_to_candidates[pinyin_without_tone].append({
                'id': candidate_id,
                'name': name
            })
            
            # 同时预计算别名的拼音
            if 'aliases' in candidate:
                for alias in candidate.get('aliases', []):
                    alias_pinyin = ''.join(lazy_pinyin(alias, style=Style.NORMAL))
                    if alias_pinyin not in self.pinyin_to_candidates:
                        self.pinyin_to_candidates[alias_pinyin] = []
                    self.pinyin_to_candidates[alias_pinyin].append({
                        'id': candidate_id,
                        'name': name,
                        'alias': alias
                    })
            
            logger.debug(f"  {name}: {pinyin_without_tone}")
        
        elapsed_time = __import__('time').time() - start_time
        logger.info(f"✅ 拼音预计算完成: {len(self.candidate_pinyins)} 个候选人")
        logger.info(f"   ⏱️  耗时: {elapsed_time*1000:.2f}ms")
        logger.info(f"   📊 拼音索引: {len(self.pinyin_to_candidates)} 个唯一拼音")
    
    def vectorize_candidates(self):
        """向量化所有候选人信息"""
        if not self.encoder or not self.candidates:
            logger.warning("编码器未提供或候选人库为空，跳过向量化")
            return
        
        logger.info("开始向量化候选人库...")
        
        for idx, candidate in enumerate(self.candidates):
            candidate_id = candidate.get('id', str(idx))
            candidate_name = candidate['name']
            
            # 构建候选人的完整文本描述（用于向量化）
            text_representations = []
            
            # 1. 姓名（必须）
            text_representations.append(candidate_name)
            
            # 2. 别名（如果存在）
            if 'aliases' in candidate:
                for alias in candidate.get('aliases', []):
                    text_representations.append(alias)
            
            # 3. 关键词（如果存在）
            if 'keywords' in candidate:
                for keyword in candidate.get('keywords', []):
                    text_representations.append(keyword)
            
            # 4. 职位描述（如果存在）
            if 'department' in candidate and 'position' in candidate:
                text_representations.append(f"{candidate['department']}{candidate['position']}")
                text_representations.append(f"{candidate_name}{candidate['position']}")
            
            # 5. 添加常用后缀（增强匹配）
            text_representations.append(f"{candidate_name}同志")
            text_representations.append(f"{candidate_name}干部")
            
            # 向量化所有文本表示
            try:
                vectors = self.encoder.encode(text_representations)
                self.candidate_vectors[candidate_id] = {
                    'name': candidate_name,
                    'vectors': vectors,
                    'texts': text_representations
                }
                logger.debug(f"  向量化候选人: {candidate_name} ({len(vectors)} 个向量)")
            except Exception as e:
                logger.error(f"向量化候选人 {candidate_name} 失败: {e}")
        
        logger.info(f"✅ 候选人向量化完成: {len(self.candidate_vectors)} 个候选人")
    
    def save_candidate_vectors(self, save_path: str = None) -> bool:
        """
        保存候选人向量到文件
        
        Args:
            save_path: 保存文件路径（默认使用 self.vectors_file）
            
        Returns:
            是否保存成功
        """
        save_path = save_path or self.vectors_file
        # 确保使用绝对路径
        save_path = os.path.abspath(save_path)
        
        if not self.encoder or not self.candidate_vectors:
            logger.warning("编码器未提供或候选人向量为空，跳过保存")
            return False
        
        try:
            # 确保目录存在
            save_dir = os.path.dirname(save_path) or os.getcwd()
            os.makedirs(save_dir, exist_ok=True)
            
            # 保存向量数据
            with open(save_path, 'wb') as f:
                pickle.dump({
                    'candidate_vectors': self.candidate_vectors,
                    'candidates': self.candidates,
                    'candidate_pinyins': self.candidate_pinyins,
                    'pinyin_to_candidates': self.pinyin_to_candidates
                }, f)
            
            logger.info(f"✅ 候选人向量已保存到: {save_path} ({len(self.candidate_vectors)} 个候选人)")
            return True
        except Exception as e:
            logger.error(f"保存候选人向量失败: {e}")
            return False
    
    def load_candidate_vectors(self, load_path: str = None) -> bool:
        """
        从文件加载候选人向量（如果文件存在，直接加载，避免重新向量化）
        
        Args:
            load_path: 加载文件路径（默认使用 self.vectors_file）
            
        Returns:
            是否加载成功
        """
        load_path = load_path or self.vectors_file
        # 确保使用绝对路径
        load_path = os.path.abspath(load_path)
        
        logger.debug(f"尝试加载候选人向量文件: {load_path}")
        logger.debug(f"文件是否存在: {os.path.exists(load_path)}")
        
        if not os.path.exists(load_path):
            logger.info(f"❌ 候选人向量文件不存在: {load_path}，将进行向量化")
            return False
        
        try:
            logger.debug(f"开始读取文件: {load_path}")
            with open(load_path, 'rb') as f:
                data = pickle.load(f)
                logger.debug(f"文件读取成功，keys: {list(data.keys())}")
                
                self.candidate_vectors = data.get('candidate_vectors', {})
                self.candidate_pinyins = data.get('candidate_pinyins', {})
                self.pinyin_to_candidates = data.get('pinyin_to_candidates', {})
                # 注意：candidates 已经在 load_candidate_library() 中加载，这里不需要覆盖
                # 但如果文件中有保存的 candidates，也可以使用（用于验证一致性）
                saved_candidates = data.get('candidates', [])
                
                logger.debug(f"加载的数据: vectors={len(self.candidate_vectors)}, pinyins={len(self.candidate_pinyins)}, pinyin_index={len(self.pinyin_to_candidates)}, saved_candidates={len(saved_candidates)}")
                
                # 验证数据完整性
                if not self.candidate_vectors:
                    logger.warning("⚠️ 加载的候选人向量为空，将重新向量化")
                    return False
                
                # 验证向量数量与候选人数量是否匹配
                if len(self.candidate_vectors) != len(self.candidates):
                    logger.warning(f"⚠️ 向量数量({len(self.candidate_vectors)})与候选人数量({len(self.candidates)})不匹配，将重新向量化")
                    return False
                
                logger.info(f"✅ 候选人向量已从文件加载: {load_path}")
                logger.info(f"   - 候选人向量: {len(self.candidate_vectors)} 个")
                logger.info(f"   - 拼音缓存: {len(self.candidate_pinyins)} 个")
                logger.info(f"   - 拼音索引: {len(self.pinyin_to_candidates)} 个")
                logger.info("   ⚡ 跳过向量化，直接使用已保存的向量（节省 30-60 秒）")
                return True
        except Exception as e:
            logger.error(f"❌ 加载候选人向量失败: {e}，将重新向量化")
            import traceback
            logger.debug(f"详细错误信息: {traceback.format_exc()}")
            return False
    
    def calculate_pinyin_similarity_fast(self, text_pinyin: str, candidate_pinyin: str) -> float:
        """
        【性能优化】计算两个拼音字符串的相似度
        直接使用拼音字符串，避免重复转换
        
        Args:
            text_pinyin: 文本的拼音
            candidate_pinyin: 候选人的拼音
            
        Returns:
            拼音相似度 (0-1)
        """
        # 完全匹配
        if text_pinyin == candidate_pinyin:
            return 1.0
        
        # 计算编辑距离相似度
        max_len = max(len(text_pinyin), len(candidate_pinyin))
        if max_len == 0:
            return 0.0
        
        distance = self._levenshtein_distance(text_pinyin, candidate_pinyin)
        similarity = 1.0 - (distance / max_len)
        
        return max(0.0, similarity)
    
    def _levenshtein_distance(self, s1: str, s2: str) -> int:
        """计算编辑距离"""
        if len(s1) < len(s2):
            return self._levenshtein_distance(s2, s1)
        
        if len(s2) == 0:
            return len(s1)
        
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        
        return previous_row[-1]
    
    def extract_candidate_mentions(self, content: str) -> List[Dict[str, Any]]:
        """
        【性能优化】从谈话内容中提取候选人名提及
        使用预计算的拼音快速匹配
        
        Args:
            content: 谈话内容
            
        Returns:
            提取到的候选人名列表，包含匹配类型和相似度
        """
        mentions = []
        
        # 1. 直接匹配候选人姓名（精确匹配）
        for candidate in self.candidates:
            name = candidate['name']
            if name in content:
                mentions.append({
                    'text': name,
                    'candidate_name': name,
                    'match_type': 'exact',
                    'similarity': 1.0
                })
                logger.debug(f"  ✅ 精确匹配: {name}")
        
        # 2. 拼音匹配（处理同音字，如"合情况"→"何庆祥"）
        if PINYIN_AVAILABLE and self.candidate_pinyins:
            # 只计算一次输入文本的拼音
            text_pinyin = ''.join(lazy_pinyin(content, style=Style.NORMAL))
            
            # 方法A：先尝试精确拼音匹配（最快，O(1)查找）
            if text_pinyin in self.pinyin_to_candidates:
                for match in self.pinyin_to_candidates[text_pinyin]:
                    mentions.append({
                        'text': content,
                        'candidate_name': match['name'],
                        'match_type': 'pinyin_exact',
                        'similarity': 1.0
                    })
                    logger.info(f"  🎯 拼音精确匹配: '{content}' -> '{match['name']}' (拼音: {text_pinyin})")
                return mentions
            
            # 方法B：相似拼音匹配（使用预计算的拼音，避免重复转换）
            best_match = None
            best_similarity = 0.0
            
            for candidate_id, pinyin_data in self.candidate_pinyins.items():
                candidate_name = pinyin_data['name']
                candidate_pinyin = pinyin_data['pinyin']
                
                # 使用预计算的拼音直接比较
                pinyin_sim = self.calculate_pinyin_similarity_fast(text_pinyin, candidate_pinyin)
                
                # 拼音相似度阈值：0.8（处理同音字）
                if pinyin_sim >= 0.8 and pinyin_sim > best_similarity:
                    best_similarity = pinyin_sim
                    best_match = candidate_name
            
            if best_match:
                mentions.append({
                    'text': content,
                    'candidate_name': best_match,
                    'match_type': 'pinyin_similar',
                    'similarity': best_similarity
                })
                logger.info(f"  🎯 拼音相似匹配: '{content}' (拼音:{text_pinyin}) -> '{best_match}' (相似度: {best_similarity:.2f})")
        
        return mentions
    
    def match_candidate_by_similarity(self, content: str, top_k: int = 1, 
                                     threshold: float = 0.8,
                                     enable_pinyin: bool = True) -> List[Dict[str, Any]]:
        """
        通过相似度匹配候选人（仅使用精确匹配+拼音匹配）
        
        Args:
            content: 被推荐人姓名（从AI输出中提取的）
            top_k: 返回前k个最相似的候选人
            threshold: 相似度阈值（默认0.8，用于拼音匹配）
            enable_pinyin: 是否启用拼音匹配
            
        Returns:
            匹配结果列表
        """
        logger.info("="*80)
        logger.info("🔍 开始被推荐人匹配（精确匹配+拼音匹配）")
        logger.info(f"被推荐人姓名: {content}")
        
        import time
        start_time = time.time()
        
        # 1. 提取候选人名提及（精确匹配+拼音匹配）
        mentions = self.extract_candidate_mentions(content)
        extract_time = time.time() - start_time
        
        logger.info(f"匹配结果: {len(mentions)} 个 (耗时: {extract_time*1000:.2f}ms)")
        for mention in mentions:
            if mention['candidate_name']:
                logger.info(f"  - {mention['text']} -> {mention['candidate_name']} "
                           f"[{mention['match_type']}] (相似度: {mention['similarity']:.2f})")
        
        # 2. 构建结果列表
        results = []
        candidate_scores = {}
        
        for mention in mentions:
            candidate_name = mention.get('candidate_name')
            if not candidate_name:
                continue
            
            match_type = mention['match_type']
            similarity = mention['similarity']
            
            # 根据匹配类型设置最终分数
            if match_type == 'exact':
                # 精确匹配：相似度 = 1.0
                score = 1.0
            elif match_type in ['pinyin_exact', 'pinyin_similar'] and enable_pinyin:
                # 拼音匹配：使用拼音相似度（>= 0.8才会出现在mentions中）
                score = similarity
            else:
                continue
            
            # 取最高分
            if candidate_name not in candidate_scores or score > candidate_scores[candidate_name]['score']:
                candidate_scores[candidate_name] = {
                    'score': score,
                    'match_type': match_type,
                    'match_text': mention['text']
                }
        
        # 3. 转换为结果格式
        for candidate_name, data in candidate_scores.items():
            candidate = self.get_candidate_by_name(candidate_name)
            if candidate:
                candidate_id = candidate.get('id', str(self.candidates.index(candidate)))
                results.append({
                    'candidate_id': candidate_id,
                    'candidate_name': candidate_name,
                    'similarity': data['score'],
                    'match_type': data['match_type'],
                    'best_match_text': data['match_text']
                })
        
        # 4. 排序并返回Top-K
        results.sort(key=lambda x: x['similarity'], reverse=True)
        top_results = results[:top_k]
        
        total_time = time.time() - start_time
        
        logger.info("="*80)
        logger.info("🎯 被推荐人匹配结果:")
        if top_results:
            for i, result in enumerate(top_results, 1):
                logger.info(f"  #{i} {result['candidate_name']}: 相似度 {result['similarity']:.4f} [{result['match_type']}]")
        else:
            logger.warning("  ⚠️ 未找到匹配的候选人")
        logger.info(f"⏱️  总耗时: {total_time*1000:.2f}ms")
        logger.info("="*80)
        
        return top_results
    
    def _simple_match_with_pinyin(self, content: str, mentions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        简单匹配（包含拼音匹配）
        """
        results = []
        candidate_scores = {}
        
        for mention in mentions:
            candidate_name = mention.get('candidate_name')
            if not candidate_name:
                continue
            
            match_type = mention['match_type']
            similarity = mention['similarity']
            
            # 根据匹配类型设置基础分数
            if match_type == 'exact':
                score = 1.0
            elif match_type in ['pinyin_exact', 'pinyin_similar']:
                score = similarity
            else:
                continue
            
            # 累积得分（取最高分）
            if candidate_name not in candidate_scores or score > candidate_scores[candidate_name]['score']:
                candidate_scores[candidate_name] = {
                    'score': score,
                    'match_type': match_type,
                    'match_text': mention['text']
                }
        
        # 转换为结果格式
        for candidate_name, data in candidate_scores.items():
            candidate = self.get_candidate_by_name(candidate_name)
            if candidate:
                candidate_id = candidate.get('id', str(self.candidates.index(candidate)))
                results.append({
                    'candidate_id': candidate_id,
                    'candidate_name': candidate_name,
                    'similarity': data['score'],
                    'vector_similarity': 0.0,
                    'mention_bonus': data['score'],
                    'pinyin_bonus': 0.0,
                    'best_match_text': f"{data['match_type']}匹配: {data['match_text']}",
                    'match_details': f"{data['match_type']}:{data['match_text']}"
                })
        
        results.sort(key=lambda x: x['similarity'], reverse=True)
        return results
    
    def get_candidate_by_name(self, name: str) -> Optional[Dict[str, Any]]:
        """根据姓名获取候选人信息"""
        for candidate in self.candidates:
            if candidate['name'] == name:
                return candidate
            # 检查别名
            if 'aliases' in candidate and name in candidate.get('aliases', []):
                return candidate
        return None
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取匹配器统计信息"""
        return {
            'total_candidates': len(self.candidates),
            'pinyin_enabled': PINYIN_AVAILABLE and len(self.candidate_pinyins) > 0,
            'total_pinyins': len(self.candidate_pinyins),
            'unique_pinyins': len(self.pinyin_to_candidates),
            'vector_enabled': len(self.candidate_vectors) > 0
        }


# 测试代码
if __name__ == '__main__':
    import sys
    from datetime import datetime
    import time
    
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    print("="*80)
    print("🎯 候选人拼音匹配测试（性能优化版）")
    print("="*80)
    
    # 检查 pypinyin 是否可用
    if not PINYIN_AVAILABLE:
        print("\n❌ pypinyin 未安装，拼音匹配功能不可用")
        print("   请运行: pip install pypinyin")
        sys.exit(1)
    
    # 创建测试候选人库
    test_library = {
        "candidates": [
            {"name": "李明", "department": "组织部", "position": "科长"},
            {"name": "王强", "department": "宣传部", "position": "副主任"},
            {"name": "张伟", "department": "纪检部", "position": "主任"},
            {"name": "刘洋", "department": "办公室", "position": "主任"},
            {"name": "陈静", "department": "财务处", "position": "处长"}
        ]
    }
    
    # 保存测试库
    with open('./test_candidate_library.json', 'w', encoding='utf-8') as f:
        json.dump(test_library, f, ensure_ascii=False, indent=2)
    
    # 创建匹配器
    print("\n【步骤1】初始化匹配器...")
    start_time = time.time()
    matcher = CandidateMatcherWithPinyin(library_path='./test_candidate_library.json')
    init_time = time.time() - start_time
    
    print(f"✅ 初始化完成，耗时: {init_time*1000:.2f}ms")
    
    # 显示统计信息
    stats = matcher.get_statistics()
    print(f"\n📊 统计信息:")
    print(f"   - 候选人总数: {stats['total_candidates']}")
    print(f"   - 拼音功能: {'✅ 已启用' if stats['pinyin_enabled'] else '❌ 未启用'}")
    print(f"   - 预计算拼音: {stats['total_pinyins']} 个")
    print(f"   - 唯一拼音: {stats['unique_pinyins']} 个")
    
    # 测试用例（包含同音字错误）
    test_cases = [
        {
            "content": "我推荐李铭同志，他工作能力强",
            "description": "同音字：李铭 -> 李明"
        },
        {
            "content": "汪强干部在项目中表现出色",
            "description": "同音字：汪强 -> 王强"
        },
        {
            "content": "张微和张伟都很优秀",
            "description": "同音字：张微 -> 张伟"
        },
        {
            "content": "留洋同志工作认真负责",
            "description": "同音字：留洋 -> 刘洋"
        }
    ]
    
    print("\n" + "="*80)
    print("🧪 开始性能测试")
    print("="*80)
    
    total_time = 0
    
    for i, test in enumerate(test_cases, 1):
        print(f"\n【测试 {i}】{test['description']}")
        print(f"内容: {test['content']}")
        print("-" * 80)
        
        test_start = time.time()
        results = matcher.match_candidate_by_similarity(
            test['content'],
            top_k=3,
            threshold=0.3
        )
        test_time = time.time() - test_start
        total_time += test_time
        
        if results:
            print(f"\n✅ 匹配成功 (耗时: {test_time*1000:.2f}ms):")
            for j, result in enumerate(results, 1):
                print(f"   {j}. {result['candidate_name']}: {result['similarity']:.2f}")
                print(f"      {result.get('match_details', '')}")
        else:
            print(f"\n❌ 未匹配到候选人 (耗时: {test_time*1000:.2f}ms)")
        
        print()
    
    # 清理测试文件
    os.remove('./test_candidate_library.json')
    
    print("="*80)
    print("📊 性能统计")
    print("="*80)
    print(f"初始化时间: {init_time*1000:.2f}ms (包含拼音预计算)")
    print(f"总测试时间: {total_time*1000:.2f}ms")
    print(f"平均匹配时间: {total_time/len(test_cases)*1000:.2f}ms")
    print(f"\n✅ 测试完成")
    print(f"\n💡 性能优势:")
    print(f"   - 启动时一次性预计算所有拼音")
    print(f"   - 匹配时直接使用缓存的拼音，避免重复转换")
    print(f"   - 建立拼音反向索引，支持O(1)快速查找")

