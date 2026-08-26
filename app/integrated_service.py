#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
干部考察智能选拔集成应用 - 内部大模型版本
直接调用企业内部大模型服务，适配前端 API 格式
支持4个场景：1-谈话推荐, 2-深入考察, 3-延申考察, 4-人选面谈
request_type: 1-1仅返回会议总结；1-2仅返回标签")
# 兼容两种调用方式：
 1. content 传入“谈话内容列表”（（用于 request_type=1-1 时只生成会议总结））
 2) content 传入“已生成好的会议总结文本”（用于 request_type=1-2 时只生成标签，避免二次生成）
"""

import os
import sys
import time
import json
import re
import logging
from datetime import datetime
from typing import List, Dict, Any, Optional, Union

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

# 导入自定义模块
from custom_llm_client import CustomLLMClient
from tag import SimpleAnalysisSystem
# 使用性能优化版拼音匹配器（启动时预计算拼音，性能提升60-429倍）
from candidate_matcher_pinyin_optimized import CandidateMatcherWithPinyin as CandidateMatcher

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 创建 FastAPI 应用
app = FastAPI(
    title="干部考察智能选拔集成应用",
    description="使用内部大模型API - 适配前端格式 - 支持4个场景",
    version="v1.0-frontend-compatible"
)

# 配置 CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局变量
llm_client: Optional[CustomLLMClient] = None
tag_analysis_system: Optional[SimpleAnalysisSystem] = None
candidate_matcher: Optional[CandidateMatcher] = None

# ==================== 数据模型 ====================

class ContentItem(BaseModel):
    """前端内容项模型"""
    speakerItem: Optional[Dict[str, Any]] = Field(default=None, description="发言人信息")
    start: int = Field(..., description="开始时间(毫秒)")
    end: int = Field(..., description="结束时间(毫秒)")
    #20260331 result: str = Field(..., description="谈话内容")#
    result: Optional[str] = Field(default=None, description="谈话内容(可为空)")
    #20260331 修改结束#
    resultTemp: Optional[str] = Field(default="", description="临时结果")
    words: Optional[List[Any]] = Field(default_factory=list, description="词汇列表")
    id: Optional[int] = Field(default=None, description="ID")
    msgtype: Optional[str] = Field(default=None, description="消息类型")

class IntegratedRequest(BaseModel):
    """前端请求模型"""
    name: str = Field(..., description="姓名")
    appointId: str = Field(..., description="任务ID")
    planId: str = Field(..., description="计划ID")
    speakId: str = Field(..., description="发言ID")
    postLevel: int = Field(..., description="岗位级别 (1-谈话推荐, 2-深入考察, 3-延申考察, 4-人选面谈)")
    request_type: Optional[str] = Field(default="1-2", description="返回类型: 1-1仅返回会议总结；1-2仅返回标签")
    # 兼容两种调用方式：
    # 1) content 传入“谈话内容列表”（前端原始结构）
    # 2) content 传入“已生成好的会议总结文本”（用于 request_type=1-2 时只生成标签，避免二次生成）
    content: Union[List[ContentItem], str] = Field(..., description="内容列表 或 已生成总结文本")
#==================== 辅助函数 ====================
# 自动添加推荐序号(修改时间:20251206)
def add_recommendation_numbers(content, original_data=None):
    """为推荐内容自动添加序号
    
    格式：序号.推荐XXX，评价内容...
    """
    if not content or '推荐' not in content:
        return content
    
    # 从原始数据中提取推荐人信息
    recommenders = []
    if original_data and isinstance(original_data, dict) and 'talkContent' in original_data:
        for talk in original_data['talkContent']:
            if isinstance(talk, dict):
                name = talk.get('name', '')
                #20260331 修改开始#
                text = talk.get('talkText') or talk.get('text') or ''
                #20260331 修改结束#
                if '推荐' in text and name:
                    recommenders.append(name)
    
    lines = content.split('\n')
    result_lines = []
    recommendation_count = 0
    current_recommender = None
    
    for line in lines:
        stripped_line = line.strip()
        
        # 跳过空行
        if not stripped_line:
            continue
        
        # 识别推荐人（单独一行，以冒号结尾）
        if stripped_line.endswith('：') or stripped_line.endswith(':'):
            current_recommender = stripped_line.rstrip('：:')
            result_lines.append(line)  # 保留推荐人行
            continue
        
        # 检查是否包含"推荐"关键词
        if '推荐' in stripped_line:
            # 检查是否已经有序号
            if re.match(r'^\d+\.', stripped_line):
                result_lines.append(stripped_line)
                continue
            
            # 确定推荐人
            recommender = None
            if recommenders and recommendation_count < len(recommenders):
                recommender = recommenders[recommendation_count]
            elif current_recommender:
                recommender = current_recommender
            
            recommendation_count += 1
            
            # 清理内容：移除推荐人名字
            cleaned_content = stripped_line
            if recommender and recommender in cleaned_content:
                cleaned_content = re.sub(r'^' + re.escape(recommender), '', cleaned_content).strip()
            
            # 确保以"推荐"开头
            if not cleaned_content.startswith('推荐'):
                if '推荐' in stripped_line:
                    idx = stripped_line.find('推荐')
                    cleaned_content = stripped_line[idx:]
            
            # 添加序号
            formatted_line = f"{recommendation_count}.{cleaned_content}"
            result_lines.append(formatted_line)
        else:
            # 其他内容保留
            if stripped_line:
                result_lines.append(stripped_line)
    
    return '\n'.join(result_lines)
#修改结束(20251206)

def convert_frontend_request(request: IntegratedRequest) -> Dict[str, Any]:
    """将前端请求格式转换为内部处理格式"""
    # 转换谈话内容
    talk_content = []
    for idx, item in enumerate(request.content):
        # 提取说话人名称
        speaker_name = "未知"
        if item.speakerItem and isinstance(item.speakerItem, dict):
            speaker_name = item.speakerItem.get("value", f"说话人{idx+1}")
        
        talk_item = {
            "name": speaker_name,
            "talkText": item.result or "",
            "voiceStartTime": item.start // 1000  # 毫秒转秒
        }
        talk_content.append(talk_item)
    
    # 构建内部格式
    return {
        "type": str(request.postLevel),
        "taskId": request.appointId,
        "planId": request.planId,
        "talkContent": talk_content
    }

def validate_and_correct_summary(content: str, 
                                recommender_name: str,
                                candidate_matcher: Optional['CandidateMatcher'] = None,
                                original_data: Optional[Dict[str, Any]] = None) -> str:
    """验证和修正AI生成的总结
    
    Args:
        content: AI生成的内容
        recommender_name: 推荐人姓名（从请求的name字段获取）
        candidate_matcher: 候选人匹配器（用于验证被推荐人）
        original_data: 原始数据（可选）
    
    Returns:
        修正后的内容
    """
    start_time = time.time()
    logger.info("="*80)
    logger.info("🔍 [AI输出验证] 开始验证和修正AI生成的内容")
    logger.info(f"推荐人: {recommender_name}")
    logger.info(f"AI原始输出: {content[:200]}...")
    
    correct_output = content
    
    # ==================== 1. 验证和修正推荐人（只与前端name对比） ====================
    logger.info("-"*80)
    logger.info("📝 步骤1: 验证推荐人（与前端name对比）")
    
    # 提取AI生成内容中的推荐人（"XXX：" 格式）
    match = re.search(r'^([^：\n]+)：', content)
    if match:
        ai_recommender = match.group(1).strip()
        logger.info(f"  检测到AI生成的推荐人: {ai_recommender}")
        
        # 只与前端name对比，不匹配就替换
        if ai_recommender != recommender_name:
            logger.warning(f"⚠️ 推荐人不匹配！AI生成: {ai_recommender} → 修正为: {recommender_name}")
            correct_output = correct_output.replace(f"{ai_recommender}：", f"{recommender_name}：", 1)
        else:
            logger.info(f"  ✅ 推荐人正确: {recommender_name}")
    else:
        logger.info(f"  未检测到推荐人，跳过验证")
    
    # ==================== 2. 验证和修正被推荐人 ====================
    logger.info("-"*80)
    logger.info("📝 步骤2: 验证被推荐人（从AI输出中提取）")
    
    # 从AI生成内容中提取"推荐"关键字后的2-3个字作为被推荐人
    ai_recommended = None
    
    # 匹配"推荐"后的2-3个中文字符作为被推荐人姓名
    match = re.search(r'推荐\s*([\u4e00-\u9fff]{2,3})', correct_output)
    if match:
        ai_recommended = match.group(1).strip()
        logger.info(f"  检测到AI生成的被推荐人: {ai_recommended}")
    else:
        logger.warning("⚠️ 未能从AI输出中提取被推荐人（未找到'推荐'关键字后的2-3个中文字符）")
    
    # 如果有候选人匹配器，验证被推荐人
    if ai_recommended and candidate_matcher:
        logger.info(f"  🔍 与候选人库进行相似度匹配...")
        
        # 使用候选人匹配器找到最相似的候选人
        match_results = candidate_matcher.match_candidate_by_similarity(
            ai_recommended,      # 只匹配提取的被推荐人姓名
            top_k=1,
            threshold=0.3
        )
        
        if match_results:
            # 获取相似度最高的候选人
            top_match = match_results[0]
            correct_recommended = top_match['candidate_name']
            similarity = top_match['similarity']
            
            logger.info(f"  匹配结果:")
            logger.info(f"    #1 {correct_recommended}: 相似度 {similarity:.4f}")
            if len(match_results) > 1:
                for i, result in enumerate(match_results[1:], 2):
                    logger.info(f"    #{i} {result['candidate_name']}: 相似度 {result['similarity']:.4f}")
            
            # 如果被推荐人不匹配，进行替换
            if ai_recommended != correct_recommended:
                logger.warning(f"⚠️ 被推荐人需要修正！")
                logger.warning(f"  AI生成: {ai_recommended}")
                logger.warning(f"  修正为: {correct_recommended} (相似度: {similarity:.4f})")
                
                # 替换被推荐人
                # 使用正则表达式确保只替换"推荐"后面的名字
                correct_output = re.sub(
                    f'推荐\\s*{re.escape(ai_recommended)}',
                    f'推荐{correct_recommended}',
                    correct_output
                )
                correct_output = re.sub(
                    f'被推荐人姓名：{re.escape(ai_recommended)}',
                    f'被推荐人姓名：{correct_recommended}',
                    correct_output
                )
                
                logger.info(f"  ✅ 替换完成")
            else:
                logger.info(f"  ✅ 被推荐人正确: {ai_recommended}")
        else:
            logger.warning(f"⚠️ 未找到匹配的候选人（相似度低于阈值）")
            logger.warning(f"  AI生成的被推荐人: {ai_recommended}")
            logger.warning(f"  建议：检查候选人库是否包含该候选人")
    elif ai_recommended:
        logger.info(f"  ⚠️ 候选人匹配器未提供，跳过被推荐人验证")
        logger.info(f"  AI生成的被推荐人: {ai_recommended}")
    
    # ==================== 3. 输出修正结果 ====================
    logger.info("-"*80)
    if correct_output != content:
        logger.info("✅ 修正完成！")
        logger.info(f"修正后内容: {correct_output[:200]}...")
    else:
        logger.info("✅ 验证通过，无需修正")
    
    end_time = time.time()
    logger.info(f"⏱️  验证耗时: {end_time - start_time:.4f}秒")
    logger.info("="*80)
    
    return correct_output

def clean_ai_response(content: str) -> str:
    """清理AI响应的格式"""
    if content:
        # 1. 移除 <think> 标签及其内容（AI的思考过程不应返回给用户）
        content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL)
        
        # 2. 清理多余的空白字符
        content = re.sub(r'\n+', '\n', content)
        content = re.sub(r' +', ' ', content)
        
        # 3. 清理重复的标点符号
        content = re.sub(r'谈话结束\s*谈话结束', '谈话结束', content)
        content = re.sub(r'。+', '。', content)
        content = re.sub(r'，+', '，', content)
        
        # 4. 去除首尾空白
        content = content.strip()
    
    return content

# ==================== 场景1：谈话推荐 ====================

def generate_summary_chat_mode(content: str, 
                                llm_client: CustomLLMClient, 
                                recommender_name: str = "推荐人", 
                                candidate_matcher: Optional['CandidateMatcher'] = None,
                                original_data: Dict[str, Any] = None) -> str:
    """场景1：谈话推荐 - 生成推荐记录"""
    start_time = time.time()
    logger.info(f"[场景1-谈话推荐] 开始执行，推荐人: {recommender_name}")

    prompt = f"""
# 角色
你是一名专业的干部考察谈话记录员，负责严格分析干部考察谈话内容，准确识别被推荐人并提取客观评价内容，最终生成规范且忠实原文的推荐记录。需严格遵守所有最高优先级规则，确保记录准确、完整、无主观扩展。

## 技能
### 技能 1：精准识别被推荐人
1. **核心规则**：从推荐人（{recommender_name}）的话语中，找到包含"我推荐"或"推荐"的表述，其后人名即为被推荐人姓名。
2. **排除规则**：提问人（考察组成员）的话语中含"推荐"，不作为判断依据。提问人（如"你好，你推荐哪位干部？"）绝对不是被推荐人，不要将提问人误认为被推荐人。
3. **多人区分**：若多个被推荐人存在（如"我推荐A...我也推荐B..."），需严格区分，分别提取评价。

### 技能 2：提取客观评价内容
1. **内容范围**：从推荐人对被推荐人的评价中，提取全部被推荐人的政治表现、作风特点、德能勤绩廉、性格特点、廉洁情况、工作业绩、性格特点、不足和改进等评价意见,及子女配偶移居情况等,尽量记录原话。
2. **客观性处理**：仅保留原始评价意见，去除所有语气词/感叹词（去除“嗯、啊、呢、吧、这个、那个”等无实义的填充词），采用陈述句形式。
3. **修剪冗余重复**：删除重复的词语（如“真的,真的很好”保留为“真的很好”）
4. **细节保留**：严格保留数字、时间、具体事件名称、成果数据等关键信息，不合并或压缩内容。
5. **评价归属绑定机制**：
   - **就近原则**：当推荐人说出"推荐XXX"后，后续所有评价默认归属于XXX，直到出现以下情况：
     1. 推荐人明确说"推荐YYY"（则切换为YYY）
     2. 评价中明确提到其他人名且上下文显示该评价属于他人
6. **多人谈话隔离墙**：
   - **物理隔离**：为每个被推荐人建立独立的"评价容器"，评价内容绝不跨容器转移
   - **切换检查**：每次被推荐人切换时，必须清空前一个评价容器的内容，防止残留
   - **交叉引用拦截**：当评价中提到"他/她"等代词时，必须追溯上文明确提到的人名

### 技能 3：生成规范记录
1.**格式强制**：严格按这个格式格式生成记录:
"{recommender_name}：推荐{{被推荐人姓名}}，{{详细记录被推荐人的政治表现、作风特点、德能勤绩廉、性格特点、廉洁情况、工作业绩、性格特点、不足和改进等评价意见,及子女配偶移居情况等}}                                              推荐{{被推荐人姓名}}，{{详细记录被推荐人的政治表现、作风特点、德能勤绩廉、性格特点、廉洁情况、工作业绩、性格特点、不足和改进等评价意见,及子女配偶移居情况等}}                                              ..."
2. **信息准确**：被推荐人姓名、评价内容需与谈话完全一致，无主观推测。

3.如果没有识别出被推荐人姓名时，总结一下整体的谈话内容。

## 限制（最高优先级规则）
- **严格忠实原文**：仅提取原始谈话中实际出现的内容，不得添加、推理、补充任何信息。
- **禁止语义扩展**：即使评价有"暗示"，也不可添加未明确的形容词或评价。
- **一对一映射**：每个评价内容需在原文找到对应原话，不可混淆或错位。
- **禁止同义替换**：保留原词原句，如"认真"≠"负责"，禁止替换。
- **禁止跨人混淆**：多个被推荐人评价需严格区分归属，不可合并或混淆。
- **保持原词汇**：直接使用谈话中出现的词汇，不进行"优化"或改写,禁止无中生有,胡编乱造。

## 补充要求
1. **被推荐人识别**：仅从推荐人（{recommender_name}）话语中的"推荐"相关表述提取，提问人问题不涉及。
2. **记录格式**：{recommender_name}使用该占位符，不替换为"说话人X"，输出仅包含`{recommender_name}：推荐{{被推荐人姓名}}，{{详细评价内容记录}}`。
3. **内容限制**：不输出解释、思考过程，不添加"推荐人姓名""被推荐人姓名"等字样，仅提取事实性内容。

## 注意事项
- 对语音转文字异常（同音字、断句不清等），可以结合上下文逻辑综合修正相关表述。
- 评价内容必须是纯粹陈述句，去除语气词与情感表达，保留所有细节。
- 多人推荐时，分别记录每个被推荐人对应的评价内容，使用独立格式。


谈话内容：
{content}
说明:
- 这个是考察组成员和推荐人的语音转文字的谈话内容,提问人一般为考察组成员,推荐人一般对被推荐人进行评价

请按照上述要求生成推荐记录： """





    
    # 记录请求 AI 模型的输入
    logger.info("="*80)
    logger.info("📤 [场景1-谈话推荐] 请求 AI 模型")
    logger.info("📥 输入AI的完整内容（整个prompt）:")
    logger.info(prompt)
    logger.info("="*80)
    
    # 调用大模型
    generate_start = time.time()
    response = llm_client.chat(
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.01,
        max_tokens=8000,
        top_p=1,
        frequency_penalty=0.01,
        presence_penalty=0.01
    )
    generate_elapsed = time.time() - generate_start
    logger.info(f"[场景1-谈话推荐] 生成推荐记录耗时: {generate_elapsed:.4f}秒")
    
    # 🆕 打印AI生成的完整内容
    logger.info("="*80)
    logger.info("📤 [场景1-谈话推荐] AI生成的完整内容:")
    logger.info(response)
    logger.info("="*80)
        
    # 清理格式
    clean_start = time.time()
    response = clean_ai_response(response)
    
    # 验证和修正（推荐人和被推荐人）
    response = validate_and_correct_summary(
        content=response,
        recommender_name=recommender_name,
        candidate_matcher=candidate_matcher,
        original_data=original_data
    )
    
    clean_elapsed = time.time() - clean_start
    logger.info(f"[场景1-谈话推荐] 清理格式化和验证耗时: {clean_elapsed:.4f}秒")
    
    # 记录 AI 模型的最终输出（验证后）
    logger.info("="*80)
    logger.info("📥 [场景1-谈话推荐] AI 模型最终输出（验证后）")
    logger.info(f"总耗时: {time.time() - start_time:.2f}秒")
    logger.info(f"输出内容: {response}")
    logger.info("="*80)
    
    return response if response else "AI模型生成失败，请检查模型状态。"

# ==================== 场景2：深入考察 ====================

def generate_summary_think_deeply(content: str, 
                                llm_client: CustomLLMClient,
                                recommender_name: str = "推荐人",
                                candidate_matcher: Optional['CandidateMatcher'] = None,
                                original_data: Dict[str, Any] = None) -> str:
    """场景2：深入考察 - 生成推荐总结"""
    start_time = time.time()
    logger.info(f"[场景2-深入考察] 开始执行，推荐人: {recommender_name}")

    prompt = f"""
# 角色
你是一名专业的干部深入考察谈话记录员，负责严格分析干部深入考察谈话内容，准确识别被推荐人并提取客观评价内容，最终生成规范且忠实原文的推荐记录。需严格遵守所有最高优先级规则，确保记录准确、完整、无主观扩展。

## 技能
### 技能 1：精准识别被推荐人
1. **核心规则**：从谈话内容中准确判断并提取被推荐人的姓名。
3. **多人区分**：若多个被推荐人存在（如"我推荐A...,我推荐B...等"），需严格区分，分别提取评价。

### 技能 2：提取客观评价内容
1. **内容范围**：从推荐人对被推荐人的评价中，提取全部被推荐人的政治表现、作风特点、德能勤绩廉、性格特点、廉洁情况、工作业绩、性格特点、不足和改进等评价意见,及子女配偶移居情况等,尽量记录原话。
2. **客观性处理**：仅保留原始评价意见，去除所有语气词/感叹词（去除“嗯、啊、呢、吧、这个、那个”等无实义的填充词），采用陈述句形式。
3. **修剪冗余重复**：删除重复的词语（如“真的,真的很好”保留为“真的很好”）
4. **细节保留**：严格保留数字、时间、具体事件名称、成果数据等关键信息，不合并或压缩内容。
5. **评价归属绑定机制**：
   - **就近原则**：当推荐人说出"推荐XXX"后，后续所有评价默认归属于XXX，直到出现以下情况：
     1. 推荐人明确说"推荐YYY"（则切换为YYY）
     2. 评价中明确提到其他人名且上下文显示该评价属于他人
6. **多人谈话隔离墙**：
   - **物理隔离**：为每个被推荐人建立独立的"评价容器"，评价内容绝不跨容器转移
   - **切换检查**：每次被推荐人切换时，必须清空前一个评价容器的内容，防止残留
   - **交叉引用拦截**：当评价中提到"他/她"等代词时，必须追溯上文明确提到的人名

### 技能 3：生成规范记录
1.**格式强制**：严格按这个格式格式生成记录:
"{recommender_name}：推荐{{被推荐人姓名}}，{{详细记录被推荐人的政治表现、作风特点、德能勤绩廉、性格特点、廉洁情况、工作业绩、性格特点、不足和改进等评价意见,及子女配偶移居情况}}
                    推荐{{被推荐人姓名}}，{{详细记录被推荐人的政治表现、作风特点、德能勤绩廉、性格特点、廉洁情况、工作业绩、性格特点、不足和改进等评价意见,及子女配偶移居情况}}    
                    ..."
2. **信息准确**：被推荐人姓名、评价内容需与谈话完全一致，无主观推测。

3.如果没有识别出被推荐人姓名时，总结一下整体的谈话内容。

## 限制（最高优先级规则）
- **严格忠实原文**：仅提取原始谈话中实际出现的内容，不得添加、推理、补充任何信息。
- **禁止语义扩展**：即使评价有"暗示"，也不可添加未明确的形容词或评价。
- **一对一映射**：每个评价内容需在原文找到对应原话，不可混淆或错位。
- **禁止同义替换**：保留原词原句，如"认真"≠"负责"，禁止替换。
- **禁止跨人混淆**：多个被推荐人评价需严格区分归属，不可合并或混淆。
- **保持原词汇**：直接使用谈话中出现的词汇，不进行"优化"或改写,禁止无中生有,胡编乱造。

## 补充要求
1. **记录格式**：{recommender_name}使用该占位符，不替换为"说话人X"，输出仅包含`{recommender_name}：推荐{{被推荐人姓名}}，{{详细评价内容记录}}`。
2. **内容限制**：不输出解释、思考过程，不���加"推荐人姓名""被推荐人姓名"等字样，仅提取事实性内容。

## 注意事项
- 对语音转文字异常（同音字、断句不清等），可以结合上下文逻辑综合修正相关表述。
- 评价内容必须是纯粹陈述句，去除语气词与情感表达，保留所有细节。
- 多人推荐时，分别记录每个被推荐人对应的评价内容，使用独立格式。

谈话内容：
{content}
说明:
- 这个是考察组成员和推荐人的语音转文字的谈话内容,提问人一般为考察组成员,推荐人{recommender_name}一般对被推荐人进行评价

请按照上述要求生成推荐记录："""
    # 记录请求 AI 模型的输入
    logger.info("="*80)
    logger.info("📤 [场景2-深入考察] 请求 AI 模型")
    logger.info("📥 输入AI的完整内容（整个prompt）:")
    logger.info(prompt)
    logger.info("="*80)
    
    # 调用大模型
    generate_start = time.time()
    response = llm_client.chat(
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.01,
        max_tokens=8000,
        top_p=1,
        frequency_penalty=0.01,
        presence_penalty=0.01
    )
    generate_elapsed = time.time() - generate_start
    logger.info(f"[场景2-深入考察] 模型生成推荐总结耗时: {generate_elapsed:.4f}秒")
    
    # 🆕 打印AI生成的完整内容
    logger.info("="*80)
    logger.info("📤 [场景2-深入考察] AI生成的完整内容:")
    logger.info(response)
    logger.info("="*80)
    
    # 清理格式
    clean_start = time.time()
    response = clean_ai_response(response)
    
    # 验证和修正（推荐人和被推荐人）
    response = validate_and_correct_summary(
        content=response,
        recommender_name=recommender_name,
        candidate_matcher=candidate_matcher,
        original_data=original_data
    )
    
    clean_elapsed = time.time() - clean_start
    logger.info(f"[场景2-深入考察] 清理格式化和验证耗时: {clean_elapsed:.4f}秒")
    
    # 记录 AI 模型的最终输出（验证后）
    logger.info("="*80)
    logger.info("📥 [场景2-深入考察] AI 模型最终输出（验证后）")
    logger.info(f"总耗时: {time.time() - start_time:.2f}秒")
    logger.info(f"输出内容: {response}")
    logger.info("="*80)
    
    return response if response else "AI模型生成失败，请检查模型状态。"

# ==================== 场景3：延申考察 ====================

def generate_summary_expanded_research(content: str, 
                                    llm_client: CustomLLMClient,
                                    recommender_name: str = "推荐人",
                                    candidate_matcher: Optional['CandidateMatcher'] = None,
                                    original_data: Dict[str, Any] = None) -> str:
    """场景3：延申考察 - 生成推荐总结"""
    start_time = time.time()
    logger.info(f"[场景3-延申考察] 开始执行，推荐人: {recommender_name}")

    prompt = f"""
# 角色
你是一名专业的干部延申考察谈话记录员，负责严格分析干部深入考察谈话内容，准确识别被推荐人并提取客观评价内容，最终生成规范且忠实原文的推荐记录。需严格遵守所有最高优先级规则，确保记录准确、完整、无主观扩展。

## 技能
### 技能 1：精准识别被推荐人
1. **核心规则**：从谈话内容中准确判断并提取被推荐人的姓名。
3. **多人区分**：若多个被推荐人存在（如"我推荐A...我也推荐B..."），需严格区分，分别提取评价。

### 技能 2：提取客观评价内容
1. **内容范围**：从推荐人对被推荐人的评价中，提取全部被推荐人的政治表现、作风特点、德能勤绩廉、性格特点、廉洁情况、工作业绩、性格特点、不足和改进情况等评价意见,及子女配偶移居情况等,尽量记录原话。
2. **客观性处理**：仅保留原始评价意见，去除所有语气词/感叹词（去除“嗯、啊、呢、吧、这个、那个”等无实义的填充词），采用陈述句形式。
3. **修剪冗余重复**：删除重复的词语（如“真的,真的很好”保留为“真的很好”）
4. **细节保留**：严格保留数字、时间、具体事件名称、成果数据等关键信息，不合并或压缩内容。
5. **评价归属绑定机制**：
   - **就近原则**：当推荐人说出"推荐XXX"后，后续所有评价默认归属于XXX，直到出现以下情况：
     1. 推荐人明确说"推荐YYY"（则切换为YYY）
     2. 评价中明确提到其他人名且上下文显示该评价属于他人
6. **多人谈话隔离墙**：
   - **物理隔离**：为每个被推荐人建立独立的"评价容器"，评价内容绝不跨容器转移
   - **切换检查**：每次被推荐人切换时，必须清空前一个评价容器的内容，防止残留
   - **交叉引用拦截**：当评价中提到"他/她"等代词时，必须追溯上文明确提到的人名

### 技能 3：生成规范记录
1.**格式强制**：严格按这个格式格式生成记录:
"{recommender_name}：推荐{{被推荐人姓名}}，{{详细记录被推荐人政治表现、作风特点、德能勤绩廉、性格特点、廉洁情况、工作业绩、性格特点、不足和改进情况等评价意见,及子女配偶移居情况等}}
                    推荐{{被推荐人姓名}}，{{详细记录被推荐人的政治表现、作风特点、德能勤绩廉、性格特点、廉洁情况、工作业绩、性格特点、不足和改进情况等评价意见,及子女配偶移居情况等}}
                    ..."
2. **信息准确**：被推荐人姓名、评价内容需与谈话完全一致，无主观推测。

3.如果没有识别出被推荐人姓名时，总结一下整体的谈话内容。

## 限制（最高优先级规则）
- **严格忠实原文**：仅提取原始谈话中实际出现的内容，不得添加、推理、补充任何信息。
- **禁止语义扩展**：即使评价有"暗示"，也不可添加未明确的形容词或评价。
- **一对一映射**：每个评价内容需在原文找到对应原话，不可混淆或错位。
- **禁止同义替换**：保留原词原句，如"认真"≠"负责"，禁止替换。
- **禁止跨人混淆**：多个被推荐人评价需严格区分归属，不可合并或混淆。
- **保持原词汇**：直接使用谈话中出现的词汇，不进行"优化"或改写,禁止无中生有,胡编乱造。

## 补充要求
1. **记录格式**：{recommender_name}使用该占位符，不替换为"说话人X"，输出仅包含`{recommender_name}：推荐{{被推荐人姓名}}，{{详细评价内容记录}}`。
2. **内容限制**：不输出解释、思考过程，不添加"推荐人姓名""被推荐人姓名"等字样，仅提取事实性内容。

## 注意事项
- 对语音转文字异常（同音字、断句不清等），可以结合上下文逻辑综合修正相关表述。
- 评价内容必须是纯粹陈述句，去除语气词与情感表达，保留所有细节。
- 多人推荐时，分别记录每个被推荐人对应的评价内容，使用独立格式。


谈话内容：
{content}
说明:
- 这个是考察组成员和推荐人的语音转文字的谈话内容,提问人一般为考察组成员,推荐人{recommender_name}一般对被推荐人进行评价

请按照上述要求生成推荐记录："""
    
    # 记录请求 AI 模型的输入
    logger.info("="*80)
    logger.info("📤 [场景3-延申考察] 请求 AI 模型")
    logger.info("📥 输入AI的完整内容（整个prompt）:")
    logger.info(prompt)
    logger.info("="*80)
    
    # 调用大模型
    generate_start = time.time()
    response = llm_client.chat(
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.01,
        max_tokens=8000,
        top_p=1,
        frequency_penalty=0.01,
        presence_penalty=0.01
    )
    generate_elapsed = time.time() - generate_start
    logger.info(f"[场景3-延申考察] 模型生成推荐总结耗时: {generate_elapsed:.4f}秒")
    
    # 🆕 打印AI生成的完整内容
    logger.info("="*80)
    logger.info("📤 [场景3-延申考察] AI生成的完整内容:")
    logger.info(response)
    logger.info("="*80)
    
    # 清理格式
    clean_start = time.time()
    response = clean_ai_response(response)
    
    # 验证和修正（推荐人和被推荐人）
    response = validate_and_correct_summary(
        content=response,
        recommender_name=recommender_name,
        candidate_matcher=candidate_matcher,
        original_data=original_data
    )
    
    clean_elapsed = time.time() - clean_start
    logger.info(f"[场景3-延申考察] 清理格式化和验证耗时: {clean_elapsed:.4f}秒")
    
    # 记录 AI 模型的最终输出（验证后）
    logger.info("="*80)
    logger.info("📥 [场景3-延申考察] AI 模型最终输出（验证后）")
    logger.info(f"总耗时: {time.time() - start_time:.2f}秒")
    logger.info(f"输出内容: {response}")
    logger.info("="*80)
    
    return response if response else "AI模型生成失败，请检查模型状态。"

# ==================== 场景4：人选面谈 ====================

def generate_summary_candidate_interview(content: str, 
                                        llm_client: CustomLLMClient,
                                        evaluator_name: str = "被考核人",
                                        original_data: Dict[str, Any] = None) -> str:
    """场景4：人选面谈 - 生成自我评价总结"""
    start_time = time.time()
    logger.info(f"[场景4-人选面谈] 开始执行，被考核人: {evaluator_name}")

    prompt = f"""
# 角色
你是一名专业的“人选面谈”谈话记录员，负责严格分析干部“人选面谈”谈话内容，准确提取自我评价内容，最终生成规范且忠实原文的自我评价记录。需严格遵守所有最高优先级规则，确保记录准确、完整、无主观扩展。

## 技能

### 技能 1：提取自我评价内容
1. **内容范围**：在被考核人"{evaluator_name}"的自我评价中，提取全部被考核人"{evaluator_name}"的政治表现、作风特点、德能勤绩廉、性格特点、廉洁情况、工作业绩、性格特点、不足和改进情况等评价意见,及子女配偶移居情况等维度自我评价，尽量记录原话。
2. **客观性处理**：仅保留原始自我评价，去除所有语气词/感叹词（去除“嗯、啊、呢、吧、这个、那个”等无实义的填充词），采用陈述句形式。
3. **修剪冗余重复**：删除重复的词语（如“真的,真的很好”保留为“真的很好”）
4. **细节保留**：严格保留数字、时间、具体事件名称、成果数据等关键信息，不合并或压缩内容。
5. **评价归属绑定机制**：
   - **就近原则**：当推荐人说出"推荐XXX"后，后续所有评价默认归属于XXX，直到出现以下情况：
     1. 推荐人明确说"推荐YYY"（则切换为YYY）
     2. 评价中明确提到其他人名且上下文显示该评价属于他人
6. **多人谈话隔离墙**：
   - **物理隔离**：为每个被推荐人建立独立的"评价容器"，评价内容绝不跨容器转移
   - **切换检查**：每次被推荐人切换时，必须清空前一个评价容器的内容，防止残留
   - **交叉引用拦截**：当评价中提到"他/她"等代词时，必须追溯上文明确提到的人名

### 技能 2：生成规范记录
1.**格式强制**：严格按这个格式生成记录:
"{evaluator_name}：
        {{自我评价内容记录}}"
2. **信息准确**：自我评价内容需与谈话完全一致，无主观推测。

## 限制（最高优先级规则）
- **严格忠实原文**：仅提取原始谈话中实际出现的内容，不得添加、推理、补充任何信息。
- **禁止语义扩展**：即使评价有"暗示"，也不可添加未明确的形容词或评价。
- **一对一映射**：每个自评价内容需在原文找到对应原话，不可混淆或错位。
- **禁止同义替换**：保留原词原句，如"认真"≠"负责"，禁止替换。
- **保持原词汇**：直接使用谈话中出现的词汇，不进行"优化"或改写,禁止无中生有,胡编乱造。

## 补充要求
1. **记录格式**：{evaluator_name}使用该占位符，不替换为"说话人X"，输出仅包含"{evaluator_name}：
        {{自我评价内容记录}}"。
2. **内容限制**：不输出解释、思考过程，不添加"被考核人姓名"等字样，仅提取事实性内容。

## 注意事项
- 对语音转文字异常（同音字、断句不清等），可以结合上下文逻辑综合修正相关表述。
- 自我评价内容必须是纯粹陈述句，去除语气词与情感表达，保留所有细节。

谈话内容：
{content}
说明:
-这个是考察组成员和被考核人"{evaluator_name}"的语音转文字的谈话内容,提问人一般为考察组成员,被考核人"{evaluator_name}"一般进行自我评价

请按照上述要求生成推荐记录：   """    
    # 记录请求 AI 模型的输入
    logger.info("="*80)
    logger.info("📤 [场景4-人选面谈] 请求 AI 模型")
    logger.info("📥 输入AI的完整内容（整个prompt）:")
    logger.info(prompt)
    logger.info("="*80)
    
    # 调用大模型
    generate_start = time.time()
    response = llm_client.chat(
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.01,
        max_tokens=8000,
        top_p=1,
        frequency_penalty=0.01,
        presence_penalty=0.01
    )
    generate_elapsed = time.time() - generate_start
    logger.info(f"[场景4-人选面谈] 模型生成自我评价总结耗时: {generate_elapsed:.4f}秒")
    
    # 🆕 打印AI生成的完整内容
    logger.info("="*80)
    logger.info("📤 [场景4-人选面谈] AI生成的完整内容:")
    logger.info(response)
    logger.info("="*80)
    
    # 清理格式
    clean_start = time.time()
    response = clean_ai_response(response)
    
    # 验证和修正（使用与场景3相同的处理方式）
    # 注意：场景4是自我评价，没有"被推荐人"，所以被推荐人验证部分会跳过
    response = validate_and_correct_summary(
        content=response,
        recommender_name=evaluator_name,  # 场景4使用evaluator_name作为推荐人参数
        candidate_matcher=None,  # 场景4不需要验证被推荐人
        original_data=original_data
    )
    
    clean_elapsed = time.time() - clean_start
    logger.info(f"[场景4-人选面谈] 清理格式化和验证耗时: {clean_elapsed:.4f}秒")
    
    # 记录 AI 模型的最终输出（验证后）
    logger.info("="*80)
    logger.info("📥 [场景4-人选面谈] AI 模型最终输出（验证后）")
    logger.info(f"总耗时: {time.time() - start_time:.2f}秒")
    logger.info(f"输出内容: {response}")
    logger.info("="*80)
    
    return response if response else "AI模型生成失败，请检查模型状态。"

# ==================== API 端点 ====================

@app.on_event("startup")
async def startup_event():
    global llm_client, tag_analysis_system, candidate_matcher
    try:
        # 使用自定义大模型客户端（配置来自环境变量）
        llm_base_url = os.getenv("LLM_BASE_URL", "http://10.10.65.104:5030")
        llm_app_id = int(os.getenv("LLM_APP_ID", "1001300033"))
        llm_app_secret = os.getenv("LLM_APP_SECRET", "24e74daf74124b0b96c9cb113162a976")
        llm_rel_app_id = int(os.getenv("LLM_REL_APP_ID", "390949940"))
        llm_client = CustomLLMClient(
            base_url=llm_base_url,
            app_id=llm_app_id,
            app_secret=llm_app_secret,
            rel_app_id=llm_rel_app_id,
        )
        logger.info(f"✅ 自定义大模型客户端初始化成功 (base_url={llm_base_url})")
        
        # 初始化标签分析系统
        logger.info("初始化标签分析系统...")
        tag_analysis_system = SimpleAnalysisSystem()
        tag_analysis_system.initialize_model()
        tag_analysis_system.load_tag_library()
        logger.info("✅ 标签分析系统初始化成功")
        
        # 初始化候选人匹配器
        logger.info("初始化候选人匹配器...")
        candidate_matcher = CandidateMatcher(
            library_path="./candidate_library.json",
            encoder=tag_analysis_system.encoder  # 使用标签系统的编码器
        )
        logger.info("✅ 候选人匹配器初始化成功")
        
        logger.info("✅ 服务启动成功 - 支持4个场景 + 智能候选人识别")
    except Exception as e:
        logger.error(f"❌ 启动失败: {e}")

@app.get("/")
async def root():
    return {
        "message": "内部大模型集成服务",
        "version": "v1.0-frontend-compatible",
        "status": "running",
        "scenarios": {
            "1": "谈话推荐",
            "2": "深入考察",
            "3": "延申考察",
            "4": "人选面谈"
        }
    }

@app.get("/health")
async def health_check():
    """健康检查"""
    return {
        "status": "正常",
        "timestamp": datetime.now().isoformat(),
        "llm_client": "正常" if llm_client else "未初始化",
        "tag_analysis_system": "正常" if tag_analysis_system else "未初始化",
        "api_format": "前端格式",
        "scenarios": ["谈话推荐", "深入考察", "延申考察", "人选面谈"]
    }


@app.post("/api/process")
async def process_integrated(request: IntegratedRequest):
    """
    集成处理接口（适配前端格式）
    支持4个场景：
    - postLevel=1: 谈话推荐
    - postLevel=2: 深入考察
    - postLevel=3: 延申考察
    - postLevel=4: 人选面谈
    """
    try:
        # 记录原始输入JSON
        logger.info("="*80)
        logger.info("📥 收到前端 POST 请求 - 原始输入JSON")
        logger.info("="*80)
        
        input_is_summary_text = isinstance(request.content, str)

        # 将请求对象转换为字典并打印完整JSON（兼容 content 为 list 或 str）
        request_content_for_log = request.content if input_is_summary_text else [
            {
                "speakerItem": item.speakerItem,
                "start": item.start,
                "end": item.end,
                "result": item.result,
                "resultTemp": item.resultTemp,
                "words": item.words,
                "id": item.id,
                "msgtype": item.msgtype
            }
            for item in request.content
        ]

        request_dict = {
            "name": request.name,
            "appointId": request.appointId,
            "planId": request.planId,
            "speakId": request.speakId,
            "postLevel": request.postLevel,
            "content": request_content_for_log
        }
        logger.info(json.dumps(request_dict, ensure_ascii=False, indent=2))
        logger.info("="*80)
        
        if input_is_summary_text:
            # 兼容：content 直接传入“已生成会议总结文本”
            internal_data = {"taskId": request.appointId, "planId": request.planId, "talkContent": []}
            task_id = request.appointId
            plan_id = request.planId
            talk_content = []
            full_content = request.content
        else:
            # 转换为内部格式
            internal_data = convert_frontend_request(request)
            task_id = internal_data["taskId"]
            plan_id = internal_data["planId"]
            talk_content = internal_data["talkContent"]
            
            # 拼接所有谈话内容
            content_lines = [f"{item['name']}: {item['talkText']}" for item in talk_content]
            full_content = "\n".join(content_lines)
        
        # 智能识别推荐人
        logger.info("="*80)
        logger.info("🔍 智能识别推荐人")
        
        # 推荐人：从请求中的 name 字段获取
        recommender = request.name
        logger.info(f"✅ 推荐人（从请求获取）: {recommender}")
        logger.info("="*80)
        
        # 被推荐人识别：在AI生成谈话记录后，通过验证环节进行
        recommended_candidate = None
        
        start_time = time.time()
        
        # 根据 postLevel 选择不同的处理场景
        post_level = request.postLevel
        request_type = str(getattr(request, "request_type", "1-2"))
        if request_type not in {"1-1", "1-2"}:
            logger.warning(f"不支持的 request_type: {request_type}，已回退为默认 1-2")
            request_type = "1-2"

        return_summary_only = request_type == "1-1"
        return_tags_only = request_type == "1-2"
        
        if input_is_summary_text:
            # 兼容：content 直接是会议总结文本，此时跳过“生成总结”步骤
            summary = full_content
            if post_level == 1:
                module_name = "谈话推荐"
            elif post_level == 2:
                module_name = "深入考察"
            elif post_level == 3:
                module_name = "延申考察"
            elif post_level == 4:
                module_name = "人选面谈"
            else:
                raise HTTPException(
                    status_code=400,
                    detail=f"不支持的场景类型: {post_level}, 支持的类型: [1, 2, 3, 4]"
                )
        elif post_level == 1:
            logger.info(f"步骤1/2: 生成推荐记录（场景1-谈话推荐）...")
            summary = generate_summary_chat_mode(
                content=full_content,
                llm_client=llm_client,
                recommender_name=recommender,
                candidate_matcher=candidate_matcher,
                original_data=internal_data
            )
            module_name = "谈话推荐"
        elif post_level == 2:
            logger.info(f"步骤1/2: 生成推荐总结（场景2-深入考察）...")
            summary = generate_summary_think_deeply(
                content=full_content,
                llm_client=llm_client,
                recommender_name=recommender,
                candidate_matcher=candidate_matcher,
                original_data=internal_data
            )
            module_name = "深入考察"
        elif post_level == 3:
            logger.info(f"步骤1/2: 生成推荐总结（场景3-延申考察）...")
            summary = generate_summary_expanded_research(
                content=full_content,
                llm_client=llm_client,
                recommender_name=recommender,
                candidate_matcher=candidate_matcher,
                original_data=internal_data
            )
            module_name = "延申考察"
        elif post_level == 4:
            logger.info(f"步骤1/2: 生成自我评价总结（场景4-人选面谈）...")
            summary = generate_summary_candidate_interview(
                content=full_content,
                llm_client=llm_client,
                evaluator_name=recommender,  # 场景4使用推荐人作为自我评价人
                original_data=internal_data
            )
            module_name = "人选面谈"
        else:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的场景类型: {post_level}, 支持的类型: [1, 2, 3, 4]"
            )
        
        summary_time = time.time() - start_time
        logger.info(f"推荐记录/总结生成完成，耗时: {summary_time:.2f}秒")
        
        # ✅ 自动添加推荐序号（适用于所有类型）
        if (not input_is_summary_text) and post_level in [1, 2, 3]:  # content为总结文本时不要二次改写
            original_data_dict = {"type": str(post_level), "talkContent": talk_content}
            summary = add_recommendation_numbers(summary, original_data_dict)
            logger.info("✅ 已自动添加推荐序号")

        tree_tags = []
        if return_tags_only:
            logger.info(f"步骤2/2: 生成标签")

            # 使用 tag.py 的标签分析系统生成标签
            if tag_analysis_system is None:
                logger.error("标签分析系统未初始化")
                tree_tags = []
            else:
                # 记录请求标签分析的输入（使用AI模型最终输出（验证后）的内容）
                logger.info("="*80)
                logger.info("📤 请求标签分析系统")
                logger.info(f"输入内容（AI模型最终输出（验证后），前2000字符）: {summary[:]}")
                logger.info("="*80)
                
                tag_start_time = time.time()
                # 调用 tag.py 的 analyze_text 方法，返回的已经是树形格式
                analysis_result = tag_analysis_system.analyze_text(
                    content=summary,
                    top_k_per_dimension=3,
                    similarity_threshold=0.7
                )
                tree_tags = analysis_result.get("tags", [])
                tag_elapsed_time = time.time() - tag_start_time
                
                # 记录标签分析的输出
                logger.info("="*80)
                logger.info("📥 标签分析系统响应")
                logger.info(f"耗时: {tag_elapsed_time:.2f}秒")
                logger.info(f"生成标签维度数: {len(tree_tags)}")
                for dimension in tree_tags:
                    logger.info(f"  - {dimension['label']}: {len(dimension.get('children', []))} 个标签")
                logger.info("="*80)
        
        total_time = time.time() - start_time
        logger.info(f"✅ 集成处理完成，总耗时: {total_time:.2f}秒")
        
        # 返回结果（需求方期望的格式）
        output_obj: Dict[str, Any] = {
            "created_at": datetime.now().isoformat(),
        }
        if return_summary_only:
            output_obj["response"] = summary if input_is_summary_text else f"{request.name}:\n {summary}"
        else:
            output_obj["tags"] = tree_tags

        response_data = {
            "success": True,
            "module": module_name,
            "type": str(request.postLevel),
            "taskId": request.appointId,
            "planId": request.planId,
            "speakers": [
                {
                    "speakId": request.speakId,
                    "name": request.name
                }
            ],
            "output": output_obj,
            "timestamp": datetime.now().isoformat()
        }
        
        # 记录完整的输出响应JSON
        logger.info("="*80)
        logger.info("📤 返回响应给前端 - 原始输出JSON")
        logger.info("="*80)
        logger.info(json.dumps(response_data, ensure_ascii=False, indent=2))
        logger.info("="*80)
        
        return response_data
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"处理失败: {e}", exc_info=True)
        request_type = str(getattr(request, "request_type", "1-2"))
        if request_type not in {"1-1", "1-2"}:
            request_type = "1-2"

        output_obj: Dict[str, Any]
        if request_type == "1-1":
            output_obj = {
                "response": "",
                "created_at": datetime.now().isoformat(),
            }
        else:
            output_obj = {
                "created_at": datetime.now().isoformat(),
                "tags": [],
            }
        return {
            "success": False,
            "module": "未知",
            "type": str(request.postLevel) if hasattr(request, 'postLevel') else "1",
            "taskId": request.appointId if hasattr(request, 'appointId') else "",
            "planId": request.planId if hasattr(request, 'planId') else "",
            "speakers": [],
            "output": output_obj,
            "timestamp": datetime.now().isoformat(),
            "error": f"处理失败: {str(e)}"
        }

if __name__ == "__main__":
    logger.info("="*60)
    logger.info("🚀 干部考察智能选拔应用 - 集成服务启动中...")
    logger.info("📋 支持的场景:")
    logger.info("  • postLevel=1: 谈话推荐")
    logger.info("  • postLevel=2: 深入考察")
    logger.info("  • postLevel=3: 延申考察")
    logger.info("  • postLevel=4: 人选面谈")
    logger.info("="*60)
    
    port = int(os.getenv("API_PORT", "5000"))
    uvicorn.run(app, host="0.0.0.0", port=port)