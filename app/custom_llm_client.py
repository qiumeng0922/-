# -*- coding: utf-8 -*-
import json
import requests
import logging

logger = logging.getLogger(__name__)


class CustomLLMClient:
    """自定义大模型客户端类"""
    
    def __init__(self, base_url, app_id, app_secret, rel_app_id):
        """
        初始化客户端
        :param base_url: 服务器地址，格式如 https://10.10.65.104:5030
        :param app_id: 应用ID
        :param app_secret: 应用密钥
        :param rel_app_id: 关联应用ID
        """
        # 解析base_url
        if "://" in base_url:
            parts = base_url.split("://")[1].split(":")
            self.ip = parts[0]
            self.port = int(parts[1]) if len(parts) > 1 else 5030
        else:
            self.ip = base_url.split(":")[0]
            self.port = int(base_url.split(":")[1]) if ":" in base_url else 5030
            
        self.app_id = app_id
        self.app_secret = app_secret
        self.rel_app_id = rel_app_id
        self.app_key = None
        
        # 初始化时获取appKey
        self._get_app_key()
    
    def _get_app_key(self):
        """第一步：获取key"""
        # 尝试HTTP，如果失败则尝试HTTPS
        for protocol in ["https"]:
            generate_key_url = f"{protocol}://{self.ip}:{self.port}/knowledgeService/extSecret/generateAppKey"
            key_headers = {"Content-Type": "application/json"}
            key_data = {
                "appId": self.app_id,
                "appSecret": self.app_secret
            }
            
            try:
                key_response = requests.post(url=generate_key_url, json=key_data, headers=key_headers, verify=False, timeout=30)
                key_response.raise_for_status()
                result = json.loads(key_response.text)
                # 修正：实际API返回格式是 resultObject.appKey
                self.app_key = result["resultObject"]["appKey"]
                logger.info(f"✅ 成功获取appKey (使用{protocol}协议): {self.app_key[:50]}...")
                return  # 成功则返回
            except Exception as e:
                logger.warning(f"使用{protocol}协议获取appKey失败: {e}")
                continue  # 尝试下一个协议
        
        # 如果所有协议都失败
        logger.error("❌ 所有协议都无法获取appKey")
        raise Exception("无法连接到LLM服务器（HTTP和HTTPS都失败）")
    
    def chat(self, messages, temperature=0.01, max_tokens=8000, top_p=1, 
             frequency_penalty=0.01, presence_penalty=0.01):
        """
        第二步：调用聊天接口
        :param messages: 对话记录，格式: [{"role": "user", "content": "问题内容"}]
        :param temperature: 温度值
        :param max_tokens: 最大token数
        :param top_p: top_p参数
        :param frequency_penalty: 频率惩罚
        :param presence_penalty: 存在惩罚
        :return: 返回生成的文本内容
        """
        # ✅ 每次请求都重新获取appKey，确保key始终有效
        self._get_app_key()
        
        headers = {
            "Content-Type": "application/json",
            "appId": str(self.app_id),
            "appKey": self.app_key
        }
        
        params = {
            "top_p": top_p,
            "frequency_penalty": frequency_penalty,
            "max_tokens": max_tokens,
            "presence_penalty": presence_penalty,  # 修正：之前拼写错误
            "temperature": temperature,
            "messages": messages,
            "relAppId": self.rel_app_id,
            "stream": False  # 添加stream参数，与实际API保持一致
        }
        
        # 尝试HTTP和HTTPS
        for protocol in ["https"]:
            url = f"{protocol}://{self.ip}:{self.port}/knowledgeService/extChatApi/chat"
            print(params)
            print(headers)
            print(url)
            try:
                response = requests.post(url=url, json=params, headers=headers, verify=False, timeout=300)
                response.raise_for_status()
                result_data = json.loads(response.text)
                
                # 修正：实际API返回格式是 choices.response[0].content
                if "choices" in result_data:
                    choices = result_data["choices"]
                    # choices是字典，包含response数组
                    if "response" in choices and isinstance(choices["response"], list):
                        response_list = choices["response"]
                        if len(response_list) > 0:
                            logger.info(f"✅ 聊天成功 (使用{protocol}协议)")
                            return response_list[0].get("content", "未找到内容")
                
                # 兜底处理
                logger.warning(f"未找到标准格式的响应，返回原始数据: {result_data}")
                return str(result_data)
                        
            except Exception as e:
                logger.warning(f"使用{protocol}协议调用聊天接口失败: {e}")
                continue  # 尝试下一个协议
        
        # 如果所有协议都失败
        logger.error("❌ 所有协议都无法调用聊天接口")
        raise Exception("无法连接到LLM服务器进行聊天（HTTP和HTTPS都失败）")


# 测试代码
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # 配置参数
    ip = "127.0.0.1"
    port = 5030
    app_id = 1001300033
    app_secret = "24e74daf74124b0b96c9cb113162a976"
    rel_app_id = 390949940 
    
    # 创建客户端
    client = CustomLLMClient(
        base_url=f"https://{ip}:{port}",
        app_id=app_id,
        app_secret=app_secret,
        rel_app_id=rel_app_id
    )
    
    # 调用聊天接口
    messages = [{"role": "user", "content": "介绍下广州"}]
    result = client.chat(messages=messages)
    print("generate result: {}".format(result))