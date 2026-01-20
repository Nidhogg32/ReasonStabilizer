# flake8: noqa
# 沿用 step2 的配置，但根据需要调整

import os


API_KEY = os.getenv("OPENAI_API_KEY", "sk-qEIfDTe3fnUm0IRFnEFsmKhNiSCyHl6oFnoiScBbwD2CTcKZ")
BASE_URL = os.getenv("OPENAI_BASE_URL", "http://43.162.122.167:42013/v1")

# 使用更强大的模型来提升实验质量
TEACHER_MODEL = "gpt-4o"        # 用于步骤拆分和改写
JUDGE_MODEL = "gpt-4o"   # 用于评估步骤关键性和质量、答案验证
GENERATOR_MODEL = "gpt-4o"      # 专门用于生成新轨迹（强模型）
WEAK_MODEL = "gpt-4o"    # 轨迹演绎模型（用于演绎评估）

# 演绎评估配置
DEDUCTION_TRIALS = 2  # 每个节点演绎的次数 (Math maybe faster, but let's keep it reasonable)


# 节点选择配置
REWRITE_SCORE_THRESHOLD = 15  # 分数 = (10 - 关键性) * 质量

# 正确率相关配置
MIN_CORRECT_RATE_IMPROVEMENT = 0.0  # 改写后正确率至少不能下降
MIN_CORRECT_RATE_FOR_ADOPTION = 0.0  # 改写后正确率至少要达到多少才考虑采用

# 正确率相等时的决策配置
# 当改写节点正确率 == 原始节点正确率时的行为
# True: 采用改写节点（倾向于尝试改进）
# False: 保留原始轨迹（保守策略）
PREFER_REWRITTEN_ON_TIE = True

# 数据处理配置
NUM_SAMPLES_TO_PROCESS = 2  # 要处理的数据条数
HIGH_QUALITY_GENERATION_ATTEMPTS = 10  # 强模型生成合格轨迹的最大尝试次数

# 断点恢复配置
ENABLE_CHECKPOINT = True  # 是否开启断点恢复功能
CHECKPOINT_FILE = "checkpoint.json"  # 断点信息保存文件
CHECKPOINT_OUTPUT_DIR = "math_enhanced_dataset"  # 断点数据保存目录

# 其他配置
DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 4096

# ===== 演绎推理专用配置 =====
# 演绎推理客户端可以使用不同的API或本地模型
# 如果不设置，默认使用主客户端的配置

# 是否使用本地部署模型进行演绎推理
REASONING_USE_LOCAL_MODEL = False

# 演绎推理API配置（如果不使用本地模型）
# 如果为None，则使用主配置的 API_KEY 和 BASE_URL
REASONING_API_KEY = None  # 例如: "your-reasoning-api-key"
REASONING_BASE_URL = None  # 例如: "http://localhost:8000"

# 本地模型配置（当 REASONING_USE_LOCAL_MODEL=True 时使用）
REASONING_LOCAL_MODEL_PATH = None  # 例如: "path/to/your/local/model"
REASONING_LOCAL_MODEL_TYPE = "transformers"  # 支持: "transformers", "vllm", "llamacpp" 等

