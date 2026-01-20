import openai
from config import API_KEY, BASE_URL
import time

class LLMClient:
    """
    一个可编程调用的、与OpenAI兼容API进行交互的客户端。
    支持重试机制和错误处理。
    """
    def __init__(self, api_key: str = None, base_url: str = None):
        self.api_key = api_key or API_KEY
        self.base_url = base_url or BASE_URL
        
        # 处理 base_url：如果已经包含 /v1，就不再添加
        if self.base_url.endswith('/v1'):
            client_url = self.base_url
        else:
            client_url = f"{self.base_url}/v1"
        
        try:
            self.client = openai.OpenAI(
                base_url=client_url,
                api_key=self.api_key
            )
            print(f"[LLMClient] 已连接到: {client_url}")
        except Exception as e:
            raise ConnectionError(f"无法初始化OpenAI客户端: {e}")

    def chat(self, 
             prompt: str, 
             model: str, 
             system_prompt: str = "You are a helpful assistant.",
             temperature: float = 0.7,
             max_tokens: int = 4096,
             retries: int = 3):
        """
        发送对话请求，并带有简单的重试机制。
        
        Args:
            prompt: 用户提示
            model: 模型名称
            system_prompt: 系统提示
            temperature: 温度参数
            max_tokens: 最大token数
            retries: 重试次数
            
        Returns:
            str: 模型响应内容
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]
        
        last_exception = None
        for attempt in range(retries):
            try:
                response = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return response.choices[0].message.content
            except Exception as e:
                last_exception = e
                print(f"  [!] 调用模型 '{model}' 失败 (尝试 {attempt + 1}/{retries}): {e}")
                if attempt < retries - 1:  # 不是最后一次尝试
                    wait_time = 2 * (attempt + 1)  # 递增等待时间
                    print(f"  [→] 等待 {wait_time} 秒后重试...")
                    time.sleep(wait_time)
        
        print(f"  [✗] 调用模型 '{model}' 在 {retries} 次尝试后彻底失败。")
        raise Exception(f"LLM调用失败: {last_exception}")
    
    def list_models(self):
        """获取可用模型列表"""
        try:
            models = self.client.models.list()
            return [model.id for model in models.data]
        except Exception as e:
            print(f"获取模型列表失败: {e}")
            return []
