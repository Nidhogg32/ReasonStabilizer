import openai
from config import (API_KEY, BASE_URL, 
                    REASONING_USE_LOCAL_MODEL, REASONING_API_KEY, REASONING_BASE_URL,
                    REASONING_LOCAL_MODEL_PATH, REASONING_LOCAL_MODEL_TYPE)
import time

class LLMClientReasoning:
    """
    专门用于演绎推理轨迹生成的LLM客户端。
    支持两种模式：
    1. 远程API模式：与OpenAI兼容API进行交互
    2. 本地模型模式：使用本地部署的模型
    
    通过 config.py 中的 REASONING_USE_LOCAL_MODEL 配置切换模式。
    """
    def __init__(self, api_key: str = None, base_url: str = None):
        self.use_local_model = REASONING_USE_LOCAL_MODEL
        self.local_model = None
        self.local_tokenizer = None
        
        if self.use_local_model:
            # 本地模型模式
            self._init_local_model()
        else:
            # 远程API模式
            self.api_key = api_key or REASONING_API_KEY or API_KEY
            self.base_url = base_url or REASONING_BASE_URL or BASE_URL
            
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
                print(f"[LLMClientReasoning] 已连接到远程API: {client_url}")
            except Exception as e:
                raise ConnectionError(f"无法初始化OpenAI客户端: {e}")
    
    def _init_local_model(self):
        """初始化本地模型"""
        print(f"[LLMClientReasoning] 正在加载本地模型...")
        
        if not REASONING_LOCAL_MODEL_PATH:
            raise ValueError("使用本地模型时必须设置 REASONING_LOCAL_MODEL_PATH")
        
        model_type = REASONING_LOCAL_MODEL_TYPE.lower()
        
        try:
            if model_type == "transformers":
                # 使用 HuggingFace Transformers
                from transformers import AutoModelForCausalLM, AutoTokenizer
                self.local_tokenizer = AutoTokenizer.from_pretrained(REASONING_LOCAL_MODEL_PATH)
                self.local_model = AutoModelForCausalLM.from_pretrained(
                    REASONING_LOCAL_MODEL_PATH,
                    device_map="auto",
                    torch_dtype="auto"
                )
                print(f"[LLMClientReasoning] 本地模型加载成功 (transformers): {REASONING_LOCAL_MODEL_PATH}")
                
            elif model_type == "vllm":
                # 使用 vLLM (需要安装 vllm 包)
                from vllm import LLM
                self.local_model = LLM(model=REASONING_LOCAL_MODEL_PATH)
                print(f"[LLMClientReasoning] 本地模型加载成功 (vLLM): {REASONING_LOCAL_MODEL_PATH}")
                
            elif model_type == "llamacpp":
                # 使用 llama.cpp Python绑定 (需要安装 llama-cpp-python)
                from llama_cpp import Llama
                self.local_model = Llama(model_path=REASONING_LOCAL_MODEL_PATH)
                print(f"[LLMClientReasoning] 本地模型加载成功 (llama.cpp): {REASONING_LOCAL_MODEL_PATH}")
                
            else:
                raise ValueError(f"不支持的本地模型类型: {model_type}。支持的类型: transformers, vllm, llamacpp")
                
        except ImportError as e:
            raise ImportError(f"加载本地模型失败，请安装相应的依赖: {e}")
        except Exception as e:
            raise RuntimeError(f"初始化本地模型失败: {e}")

    def chat(self, 
             prompt: str, 
             model: str, 
             system_prompt: str = "You are a helpful assistant.",
             temperature: float = 0.7,
             max_tokens: int = 4096,
             retries: int = 3):
        """
        发送对话请求，并带有简单的重试机制。
        根据配置自动选择本地模型或远程API。
        
        Args:
            prompt: 用户提示
            model: 模型名称 (本地模型模式下此参数会被忽略)
            system_prompt: 系统提示
            temperature: 温度参数
            max_tokens: 最大token数
            retries: 重试次数
            
        Returns:
            str: 模型响应内容
        """
        if self.use_local_model:
            return self._chat_local(prompt, system_prompt, temperature, max_tokens, retries)
        else:
            return self._chat_remote(prompt, model, system_prompt, temperature, max_tokens, retries)
    
    def _chat_remote(self, prompt: str, model: str, system_prompt: str, 
                     temperature: float, max_tokens: int, retries: int):
        """使用远程API进行对话"""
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
                print(f"  [!] 调用远程模型 '{model}' 失败 (尝试 {attempt + 1}/{retries}): {e}")
                if attempt < retries - 1:
                    wait_time = 2 * (attempt + 1)
                    print(f"  [→] 等待 {wait_time} 秒后重试...")
                    time.sleep(wait_time)
        
        print(f"  [✗] 调用远程模型 '{model}' 在 {retries} 次尝试后彻底失败。")
        raise Exception(f"远程LLM调用失败: {last_exception}")
    
    def _chat_local(self, prompt: str, system_prompt: str, 
                    temperature: float, max_tokens: int, retries: int):
        """使用本地模型进行对话"""
        model_type = REASONING_LOCAL_MODEL_TYPE.lower()
        
        last_exception = None
        for attempt in range(retries):
            try:
                if model_type == "transformers":
                    # 使用 HuggingFace Transformers
                    full_prompt = f"{system_prompt}\n\nUser: {prompt}\n\nAssistant:"
                    inputs = self.local_tokenizer(full_prompt, return_tensors="pt").to(self.local_model.device)
                    
                    outputs = self.local_model.generate(
                        **inputs,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        do_sample=temperature > 0,
                        pad_token_id=self.local_tokenizer.eos_token_id
                    )
                    
                    response = self.local_tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
                    return response.strip()
                    
                elif model_type == "vllm":
                    # 使用 vLLM
                    from vllm import SamplingParams
                    full_prompt = f"{system_prompt}\n\nUser: {prompt}\n\nAssistant:"
                    
                    sampling_params = SamplingParams(
                        temperature=temperature,
                        max_tokens=max_tokens
                    )
                    
                    outputs = self.local_model.generate([full_prompt], sampling_params)
                    return outputs[0].outputs[0].text.strip()
                    
                elif model_type == "llamacpp":
                    # 使用 llama.cpp
                    full_prompt = f"{system_prompt}\n\nUser: {prompt}\n\nAssistant:"
                    
                    response = self.local_model(
                        full_prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        stop=["User:", "\n\n"]
                    )
                    
                    return response['choices'][0]['text'].strip()
                    
            except Exception as e:
                last_exception = e
                print(f"  [!] 调用本地模型失败 (尝试 {attempt + 1}/{retries}): {e}")
                if attempt < retries - 1:
                    wait_time = 2 * (attempt + 1)
                    print(f"  [→] 等待 {wait_time} 秒后重试...")
                    time.sleep(wait_time)
        
        print(f"  [✗] 调用本地模型在 {retries} 次尝试后彻底失败。")
        raise Exception(f"本地LLM调用失败: {last_exception}")
    
    def list_models(self):
        """获取可用模型列表"""
        if self.use_local_model:
            # 本地模型模式：返回本地模型路径
            return [REASONING_LOCAL_MODEL_PATH] if REASONING_LOCAL_MODEL_PATH else []
        else:
            # 远程API模式：从API获取
            try:
                models = self.client.models.list()
                return [model.id for model in models.data]
            except Exception as e:
                print(f"获取模型列表失败: {e}")
                return []

