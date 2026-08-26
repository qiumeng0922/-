#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
干部考察智能选拔集成应用 - 内部大模型版本
直接调用企业内部大模型服务，适配前端 API 格式
支持4个场景：1-谈话推荐, 2-深入考察, 3-延申考察, 4-人选面谈
"""

import os
import sys
import time
import json
import re
import logging
from datetime import datetime
from typing import List, Dict, Any, Optional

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
    result: str = Field(..., description="谈话内容")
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
    content: List[ContentItem] = Field(..., description="内容列表")

# ==================== 辅助函数 ====================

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
            "talkText": item.result,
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
请作为记录员分析以下干部考察谈话内容，准确识别被推荐人并提取所有重要评价要点，生成客观且详细的记录。

重要说明：
**推荐人是：{recommender_name}**
请在生成的记录中使用"{recommender_name}"而不是"说话人X"或其他称呼。

要求：
1. 推荐人已明确是"{recommender_name}"，你只需要识别被推荐人是谁
2. 提取推荐人对被推荐人的具体评价内容，保留所有重要细节
3. 严格按照这个格式生成记录：
"{recommender_name}：
        推荐{{被推荐人姓名}}，{{详细评价内容记录}}"

⚠️ 被推荐人识别规则（非常重要）：
- 被推荐人必须是推荐人话语中"我推荐XXX"、"推荐XXX"等表述中的XXX
- 提问人（如"你好，你推荐哪位干部？"）绝对不是被推荐人，不要将提问人误认为被推荐人
- 必须从推荐人（{recommender_name}）的话语中识别被推荐人，而不是从提问人的话语中识别
- 如果推荐人说"我推荐黄松波"，那么被推荐人就是"黄松波"，而不是提问人
- 仔细分析谈话内容，找到推荐人明确说出"推荐"或"我推荐"后的人名

注意：
- 谈话内容是语音转文字的记录,可能存在同音字与实际字不一致的情况,断句不准确的情况以及考察组成员与推荐人内容没有间隔等情况,需要根据上下文进行判断修正
- 不要输出任何其他解释或思考过程
- 对评价内容采用纯粹客观的记录，不要总结，去除所有语气词和情感表达
- 对评价内容使用陈述句进行事实陈述，不要过分修饰，不要添加任何主观评价
- 推荐人必须使用"{recommender_name}"，不要使用"说话人1"、"说话人2"等
- 保留所有重要的评价细节，不要压缩内容
- 不要输出"推荐人姓名"、"被推荐人姓名"等字样



谈话内容：
{content}
说明:
- 这个是考察组成员和被推荐人的语音转文字的谈话内容,提问人一般为考察组成员,推荐人一般对被推荐人进行评价

请按照上述要求生成推荐记录："""
    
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
请仔细分析以下干部考察谈话内容，准确识别被推荐人并提取推荐理由，生成推荐记录。

重要说明：
**推荐人是：{recommender_name}**
请在生成的总结中使用"{recommender_name}"而不是"说话人X"或其他称呼。

要求：
1. 推荐人已明确是"{recommender_name}"，你只需要识别被推荐人是谁
2. 提取推荐人对被推荐人的具体评价内容
3. 严格按照这个格式生成总结：
"{recommender_name}：
        推荐{{被推荐人姓名}}，{{评价内容总结}}。"

4. 示例:
    "赵六：
        推荐张飞，大局意识强，统筹协调能力好，执行力强，团队带的好，认可度高"

注意：
- 谈话内容是语音转文字的记录,可能存在同音字与实际字不一致,断句不准确以及考察组成员与推荐人内容没有间隔等情况,需要根据上下文进行判断修正
- 不要输出任何其他解释或思考过程
- 推荐人必须使用"{recommender_name}"，不要使用"说话人1"、"说话人2"等
- 必须包含"推荐"关键字，格式为"推荐XXX，评价内容"
- 对评价内容采用纯粹客观的记录，不要总结，去除所有语气词和情感表达
- 对评价内容使用陈述句进行事实陈述，不要过分修饰，不要添加任何主观评价
- 如果谈话中没有明确的评价内容，请如实说明
- 不要输出"推荐人姓名","推荐人姓名","推荐被推荐人姓名"字样

谈话内容：
{content}
说明:
- 这个是考察组成员和被推荐人的语音转文字的谈话内容,提问人一般为考察组成员,推荐人一般对被推荐人进行评价


请按照上述要求生成推荐总结："""
    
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
请仔细分析以下干部考察谈话内容，准确识别被推荐人并提取推荐理由，生成推荐总结。

重要说明：
**推荐人是：{recommender_name}**
请在生成的总结中使用"{recommender_name}"而不是"说话人X"或其他称呼。

要求：
1. 推荐人已明确是"{recommender_name}"，你只需要识别被推荐人是谁
2. 提取推荐人对被推荐人的具体评价内容
3. 严格按照这个格式生成总结：
"{recommender_name}：
        推荐{{被推荐人姓名}}，{{具体评价内容}}。"

4. 示例：
    "李四：
        推荐曹操，大局意识强，统筹协调能力好，执行力强，团队带的好，认可度高"

5. 注意：
- 谈话内容是语音转文字的记录,可能存在同音字与实际字不一致,断句不准确以及考察组成员与推荐人内容没有间隔等情况,需要根据上下文进行判断修正
- 只输出总结内容，不要输出任何其他解释或思考过程
- 推荐人必须使用"{recommender_name}"，不要使用"说话人1"、"说话人2"等
- 必须包含"推荐"关键字，格式为"推荐XXX，评价内容"
- 严格按照要求格式生成记录
- 对评价内容采用纯粹客观的记录，不要总结，去除所有语气词和情感表达
- 对评价内容使用陈述句进行事实陈述，不要过分修饰，不要添加任何主观评价
- 如果谈话中没有明确的评价内容，请如实说明
- 不要输出"推荐人姓名","推荐人姓名","推荐被推荐人姓名"字样


谈话内容：
{content}
 说明:
 - 这个是考察组成员和被推荐人的语音转文字的谈话内容,提问人一般为考察组成员,推荐人一般对被推荐人进行评价

请按照上述要求生成推荐总结："""
    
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
请仔细分析以下干部考察谈话内容，并提取自我评价内容，生成自我评价总结。

重要说明：
**被考核人是：{evaluator_name}**
请在生成的总结中使用"{evaluator_name}"而不是"说话人X"或其他称呼。

要求：
1. 被考核人已明确是"{evaluator_name}"
2. 提取被考核人的自我评价内容
3. 按照以下格式生成总结：
"{evaluator_name}：
        [自我评价内容总结]"

4. 示例:
    "李四：
        我综合能力强，政策理解透彻"

注意：
- 谈话内容是语音转文字的记录,可能存在同音字与实际字不一致,断句不准确以及考察组成员与被推荐人内容没有间隔等情况,需要根据上下文进行判断修正
- 不要输出任何其他解释或思考过程
- 被考核人必须使用"{evaluator_name}"，不要使用"说话人1"、"说话人2"等
- 对自我评价的核心内容进行总结
- 生成内容要求简洁明了
- 如果谈话中没有明确的自我评价，请如实说明

谈话内容：
{content}
说明:
-这个是考察组成员和被推荐人的语音转文字的谈话内容,提问人一般为考察组成员,被推荐人一般进行自我评价


请按照上述要求生成自我评价总结："""
    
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
        # 使用自定义大模型客户端
        llm_client = CustomLLMClient(
            base_url="https://127.0.0.1:5030",
            app_id=1001300033,
            app_secret="24e74daf74124b0b96c9cb113162a976",
            rel_app_id=390949940
        )
        logger.info("✅ 自定义大模型客户端初始化成功")
        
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
        
        # 将请求对象转换为字典并打印完整JSON
        request_dict = {
            "name": request.name,
            "appointId": request.appointId,
            "planId": request.planId,
            "speakId": request.speakId,
            "postLevel": request.postLevel,
            "content": [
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
        }
        logger.info(json.dumps(request_dict, ensure_ascii=False, indent=2))
        logger.info("="*80)
        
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
        
        if post_level == 1:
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
            # 使用AI模型最终输出（验证后）的内容作为标签分析的输入
            analysis_result = tag_analysis_system.analyze_text(
                content=summary,
                top_k_per_dimension=3,
                similarity_threshold=0.6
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
            "output": {
                "response": summary,
                "created_at": datetime.now().isoformat(),
                "tags": tree_tags
            },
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
        return {
            "success": False,
            "module": "未知",
            "type": str(request.postLevel) if hasattr(request, 'postLevel') else "1",
            "taskId": request.appointId if hasattr(request, 'appointId') else "",
            "planId": request.planId if hasattr(request, 'planId') else "",
            "speakers": [],
            "output": {
                "response": "",
                "created_at": datetime.now().isoformat(),
                "tags": []
            },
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
    
    uvicorn.run(app, host="0.0.0.0", port=5000)
