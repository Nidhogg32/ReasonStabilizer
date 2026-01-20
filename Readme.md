# Step3 数学轨迹增强流水线 - 完整使用指南

## 📋 目录
1. [项目简介](#项目简介)
2. [核心功能](#核心功能)
3. [环境配置](#环境配置)
4. [数据准备](#数据准备)
5. [配置说明](#配置说明)
6. [运行步骤](#运行步骤)
7. [输出结果](#输出结果)
8. [常见问题](#常见问题)
9. [高级用法](#高级用法)
10. [断点恢复](#断点恢复)

---

## 项目简介

**Step3 数学轨迹增强流水线**是 AgentRL 项目的第三步，专注于对数学推理数据进行智能增强。

### 主要特点
- ✅ **自动化流水线**：从原始数据到增强数据一键完成
- 🎯 **质量优先**：通过多维度评估确保数据质量
- 🔄 **演绎评估**：通过实际推理验证改写效果
- 💾 **断点续传**：支持中断后继续处理
- 📊 **详细日志**：完整记录处理过程和决策依据

### 工作流程
```
原始数学问题 → 轨迹解析 → 步骤拆分 → 关键性评估 → 质量评估 
    ↓
步骤改写 → 演绎验证 → 轨迹重构 → 答案验证 → 增强数据输出
```

---

## 核心功能

### 1. 推理轨迹解析
自动解析包含 `<plan>`、`<think>`、`<answer>` 等标签的结构化推理轨迹。

### 2. 步骤拆分与评估
- **粗粒度拆分**：将推理过程拆分为3-8个高层次步骤
- **关键性评估**：识别对解题至关重要的关键步骤（1-10分）
- **质量评估**：评估步骤的清晰度和表达质量（1-10分）

### 3. 智能改写
对关键且表达质量不佳的步骤进行改写：
- **改写阈值**：分数 = (10 - 关键性) × 质量，低于阈值才改写
- **保持数学正确性**：只改进表达，不改变数学内容
- **增强清晰度**：消除模糊表达，添加必要的中间步骤

### 4. 演绎评估
使用弱模型多次演绎，验证改写效果：
- **多次采样**：默认每个节点演绎2次（可配置）
- **正确率对比**：对比原始轨迹和改写轨迹的演绎正确率
- **智能决策**：根据正确率提升情况决定是否采用改写

### 5. 轨迹重构
将改进的步骤融合为自然流畅的推理轨迹：
- **TODO列表格式**：使用任务列表结构组织推理过程
- **渐进完成标记**：逐步标记任务完成状态
- **保持结构一致**：输出 `<think>` + `<answer>` 格式

---

## 环境配置

### 系统要求
- **Python**：3.9 或更高版本
- **操作系统**：Windows / Linux / macOS
- **内存**：建议 8GB 以上
- **网络**：需要访问 OpenAI 兼容 API

### 安装步骤

#### 1. 进入项目目录
```bash
cd step3_math_pipeline
```

#### 2. 创建虚拟环境（推荐）
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/macOS
python3 -m venv venv
source venv/bin/activate
```

#### 3. 安装依赖
```bash
pip install -r requirements.txt
```

依赖包包括：
- `openai`：API 调用
- `python-dotenv`：环境变量管理
- 其他标准库

---

## 数据准备

### 输入数据格式

数据文件位置：`math_dataset/openr1_math_sft_default.jsonl`

每行一个 JSON 对象，示例格式：

```json
{
  "problem": "一艘船在静水中的速度是 x km/h，河流速度是 y km/h...",
  "response": "<think>\nTODO List:\n- [ ] 理解问题\n...\n</think>\n<answer>\\boxed{15}</answer>",
  "answer": "15"
}
```

#### 必需字段
- **问题字段**（三选一）：`problem` / `instruction` / `prompt`
- **输出字段**（二选一）：`response` / `output`
- **答案字段**：`answer`（标准答案，用于验证）

#### 数据质量要求
1. **结构化输出**：`response` 应包含 `<think>` 和 `<answer>` 标签
2. **完整推理过程**：包含详细的推理步骤
3. **标准答案**：提供明确的正确答案

### 数据准备示例

```python
# 示例：将你的数据转换为所需格式
import json

data = []
for item in your_raw_data:
    data.append({
        "problem": item["question"],
        "response": item["model_output"],
        "answer": item["ground_truth"]
    })

# 保存为 JSONL
with open("math_dataset/openr1_math_sft_default.jsonl", "w", encoding="utf-8") as f:
    for item in data:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
```

---

## 配置说明

配置文件：`config.py`

### API 配置

```python
# 方式1：环境变量（推荐）
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="http://your-api-endpoint/v1"

# 方式2：直接修改 config.py
API_KEY = "your-api-key"
BASE_URL = "http://your-api-endpoint/v1"
```

### 模型配置

```python
TEACHER_MODEL = "gpt-4o"        # 步骤拆分、改写（需要强模型）
JUDGE_MODEL = "gpt-4o"          # 评估、验证（需要判断能力）
GENERATOR_MODEL = "gpt-4o"      # 轨迹生成（需要强模型）
WEAK_MODEL = "gpt-4o"           # 演绎评估（用于模拟弱模型）
```

**建议配置**：
- 质量优先：所有模型都使用 `gpt-4o` 或更强模型
- 成本优化：JUDGE_MODEL 和 WEAK_MODEL 可使用 `gpt-3.5-turbo`

### 核心参数配置

#### 1. 数据处理量
```python
NUM_SAMPLES_TO_PROCESS = 2  # 每次处理的样本数
```
- 测试阶段：建议设为 1-5
- 生产环境：根据需要设置

#### 2. 演绎评估参数
```python
DEDUCTION_TRIALS = 2  # 每个节点演绎次数
```
- 更多次数 = 更准确的评估，但成本更高
- 建议值：2-5

#### 3. 改写阈值
```python
REWRITE_SCORE_THRESHOLD = 15  # 分数 = (10 - 关键性) × 质量
```
- 分数越低的步骤越需要改写
- 建议值：10-20

#### 4. 正确率要求
```python
MIN_CORRECT_RATE_IMPROVEMENT = 0.0      # 改写后正确率提升要求
MIN_CORRECT_RATE_FOR_ADOPTION = 0.0     # 采用改写的最低正确率
PREFER_REWRITTEN_ON_TIE = True          # 正确率相等时是否偏好改写
```

#### 5. 生成重试次数
```python
HIGH_QUALITY_GENERATION_ATTEMPTS = 10  # 强模型生成合格轨迹的最大尝试次数
```

#### 6. 断点恢复配置
```python
ENABLE_CHECKPOINT = True                          # 启用断点恢复
CHECKPOINT_FILE = "checkpoint.json"                # 断点文件位置
CHECKPOINT_OUTPUT_DIR = "math_enhanced_dataset"    # 中间结果保存目录
```

---

## 运行步骤

### 快速开始

#### 1. 确认数据文件存在
```bash
# 检查数据文件
ls math_dataset/openr1_math_sft_default.jsonl
```

#### 2. 配置 API
```bash
# 设置环境变量（推荐）
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="http://your-api-endpoint/v1"
```

#### 3. 运行流水线
```bash
python main_math_pipeline.py
```

### 运行时输出示例

```
日志文件已创建: logs/math_pipeline_20251216_224249.log
开始时间: 2025-12-16 22:42:49
======================================================================

=== 开始处理样本 1/2 ===
问题: 一艘船在静水中的速度是 x km/h...
标准答案: 15

--- 步骤1：解析原始推理轨迹 ---
成功解析轨迹，提取<think>内容...

--- 步骤2：拆分推理步骤 ---
已拆分为 5 个步骤

--- 步骤3：评估步骤关键性和质量 ---
Step 1: 关键性=8, 质量=6, 分数=12 → 需要改写
Step 2: 关键性=9, 质量=7, 分数=7 → 需要改写
...

--- 步骤4：改写关键步骤 ---
改写 Step 1...
改写 Step 2...

--- 步骤5：演绎评估 ---
原始轨迹演绎正确率: 1/2 (50%)
改写轨迹演绎正确率: 2/2 (100%)
正确率提升: +50% → 采用改写版本

--- 步骤6：生成新轨迹 ---
尝试 1: 生成轨迹...
答案验证: 正确 ✓

✅ 样本1处理完成
======================================================================
```

---

## 输出结果

### 1. 增强数据集

**位置**：`math_enhanced_dataset/math_sft_enhanced.jsonl`

**格式**：每行一个 JSON 对象

```json
{
  "problem": "原始问题",
  "enhanced_response": "<think>\nTODO List:\n...\n</think>\n<answer>\\boxed{15}</answer>",
  "original_response": "原始输出",
  "answer": "15",
  "metadata": {
    "enhanced": true,
    "rewritten_steps": [1, 2],
    "original_deduction_rate": 0.5,
    "rewritten_deduction_rate": 1.0,
    "processing_timestamp": "2025-12-16 22:45:30"
  }
}
```

#### 字段说明
- `enhanced_response`：增强后的推理轨迹
- `original_response`：原始推理轨迹
- `metadata.enhanced`：是否被改写（true/false）
- `metadata.rewritten_steps`：被改写的步骤ID列表
- `metadata.*_deduction_rate`：演绎正确率对比

### 2. 详细日志

**位置**：`logs/math_pipeline_YYYYMMDD_HHMMSS.log`

**内容包括**：
- 每个样本的完整处理过程
- 步骤拆分结果
- 评估分数和决策依据
- 改写前后对比
- 演绎评估详情
- 错误和异常信息

### 3. 演绎对比表格

**位置**：`logs/deduction_comparison_YYYYMMDD_HHMMSS.csv`

**列名**：
- 样本索引
- 问题摘要
- 标准答案
- 原始正确率、改写后正确率
- 正确率提升
- 改写步骤ID
- 决策结果
- 时间戳

可用 Excel 打开查看统计结果。

### 4. 断点文件

**位置**：`checkpoint.json`

记录处理进度，用于断点恢复：
```json
{
  "last_processed_index": 5,
  "total_samples": 100,
  "timestamp": "2025-12-16T22:45:30",
  "output_file": "math_enhanced_dataset/math_sft_enhanced.jsonl"
}
```

---

## 常见问题

### Q1: API 调用失败怎么办？

**错误示例**：
```
Error calling OpenAI API: Connection timeout
```

**解决方案**：
1. 检查网络连接
2. 确认 API Key 正确
3. 确认 BASE_URL 可访问
4. 检查 API 配额是否用尽

```bash
# 测试 API 连接
curl -X POST "http://your-api-endpoint/v1/chat/completions" \
  -H "Authorization: Bearer your-api-key" \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o","messages":[{"role":"user","content":"test"}]}'
```

### Q2: 处理速度太慢？

**优化建议**：
1. 减少 `DEDUCTION_TRIALS`（从 5 降到 2）
2. 减少 `HIGH_QUALITY_GENERATION_ATTEMPTS`
3. 使用更快的模型（如 `gpt-3.5-turbo`）
4. 启用批处理（修改代码支持并发）

### Q3: 内存不足？

**解决方案**：
1. 减小 `NUM_SAMPLES_TO_PROCESS`，分批处理
2. 关闭其他占用内存的程序
3. 使用更简洁的日志配置

### Q4: 数据格式错误？

**常见错误**：
```
KeyError: 'problem'
```

**检查清单**：
- ✅ 数据文件是 JSONL 格式（每行一个 JSON）
- ✅ 每行包含 `problem`/`instruction`/`prompt` 之一
- ✅ 每行包含 `response`/`output` 之一
- ✅ JSON 格式正确（可用 `json.loads()` 测试）

### Q5: 如何中断后继续处理？

启用断点恢复功能：
```python
# config.py
ENABLE_CHECKPOINT = True
```

中断后再次运行会自动从断点继续：
```bash
python main_math_pipeline.py
```

### Q6: 生成的轨迹不符合格式要求？

检查 `prompts.py` 中的提示词，特别是：
- `STEP_TO_NATURAL_FUSION_PROMPT`：轨迹融合提示词
- 确保提示词明确要求输出 `<think>` 和 `<answer>` 标签

---

## 高级用法

### 自定义评估标准

修改 `prompts.py` 中的评估提示词：

```python
# 示例：调整质量评估标准
STEP_QUALITY_ASSESSMENT_PROMPT = """
... 
**Strict Scoring Standards (Clarity & Ambiguity):**
- **10 (Perfect)**: 你的新标准...
...
"""
```

### 自定义改写策略

修改 `config.py` 中的阈值参数：

```python
# 更激进的改写（改写更多步骤）
REWRITE_SCORE_THRESHOLD = 20  # 提高阈值

# 更保守的改写（只改写最差的步骤）
REWRITE_SCORE_THRESHOLD = 10  # 降低阈值
```

### 批量处理大数据集

```python
# 方案1：分批处理
# 修改 config.py
NUM_SAMPLES_TO_PROCESS = 100  # 每批100个

# 多次运行，每次处理100个
for i in range(10):
    python main_math_pipeline.py
```

```python
# 方案2：修改代码支持指定范围
# 在 main_math_pipeline.py 中添加参数
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--start", type=int, default=0)
parser.add_argument("--end", type=int, default=None)
```

### 使用本地模型

修改 `config.py`：

```python
# 启用本地模型
REASONING_USE_LOCAL_MODEL = True
REASONING_LOCAL_MODEL_PATH = "path/to/your/local/model"
REASONING_LOCAL_MODEL_TYPE = "transformers"  # 或 "vllm"
```

需要额外配置 `llm_client_reasoning.py` 以支持本地模型加载。

### 调整并发处理

默认是串行处理，可以修改代码支持并发：

```python
from concurrent.futures import ThreadPoolExecutor

def process_batch(samples):
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(process_single_sample, samples))
    return results
```

**注意**：并发会增加 API 调用频率，注意速率限制。

---

## 断点恢复

### 启用断点恢复

```python
# config.py
ENABLE_CHECKPOINT = True
CHECKPOINT_FILE = "checkpoint.json"
CHECKPOINT_OUTPUT_DIR = "math_enhanced_dataset"
```

### 工作原理

1. **自动保存进度**：每处理完一个样本，自动保存进度和结果
2. **断点检测**：启动时自动检测断点文件
3. **继续处理**：从上次中断位置继续

### 重置进度

如果想从头开始，删除断点文件：

```bash
rm checkpoint.json
rm -rf math_enhanced_dataset/
```

### 断点文件内容

```json
{
  "last_processed_index": 42,
  "total_samples": 100,
  "timestamp": "2025-12-16T22:45:30.123456",
  "output_file": "math_enhanced_dataset/math_sft_enhanced.jsonl",
  "config_snapshot": {
    "NUM_SAMPLES_TO_PROCESS": 100,
    "DEDUCTION_TRIALS": 2
  }
}
```

---

## 性能参考

### 处理时间估算

以 `DEDUCTION_TRIALS=2` 为例，单个样本大约需要：

| 步骤 | 时间 | API 调用次数 |
|------|------|--------------|
| 步骤拆分 | 5-10秒 | 1 |
| 关键性评估 | 5-15秒 | 5个步骤 × 1 |
| 质量评估 | 5-15秒 | 5个步骤 × 1 |
| 步骤改写 | 10-20秒 | 2-3个步骤 × 1 |
| 演绎评估（原始） | 10-20秒 | 2次 × 1 |
| 演绎评估（改写） | 10-20秒 | 2次 × 1 |
| 轨迹生成 | 10-20秒 | 1-3次尝试 |
| 答案验证 | 2-5秒 | 1 |
| **总计** | **约 60-120秒** | **约 15-25次** |

### 成本估算（假设使用 OpenAI API）

以 GPT-4o 为例：
- 输入：$5 / 1M tokens
- 输出：$15 / 1M tokens

单个样本大约消耗：
- 输入：约 20K tokens
- 输出：约 5K tokens
- **成本**：约 $0.15-0.20

处理 1000 个样本约需：**$150-200**

### 优化建议

1. **降低成本**：
   - JUDGE_MODEL 和 WEAK_MODEL 使用 `gpt-3.5-turbo`
   - 减少 `DEDUCTION_TRIALS`
   - 提高 `REWRITE_SCORE_THRESHOLD`（减少改写数量）

2. **提高质量**：
   - 所有模型使用 `gpt-4o` 或更强
   - 增加 `DEDUCTION_TRIALS`
   - 降低 `REWRITE_SCORE_THRESHOLD`（改写更多步骤）

3. **平衡方案**：
   - TEACHER/GENERATOR 使用 `gpt-4o`
   - JUDGE/WEAK 使用 `gpt-3.5-turbo`
   - DEDUCTION_TRIALS = 2-3

---

## 数据质量检查

### 检查输出质量

```python
import json

# 读取增强数据
with open("math_enhanced_dataset/math_sft_enhanced.jsonl", "r", encoding="utf-8") as f:
    data = [json.loads(line) for line in f]

# 统计信息
total = len(data)
enhanced_count = sum(1 for item in data if item.get("metadata", {}).get("enhanced", False))
avg_improvement = sum(
    item["metadata"]["rewritten_deduction_rate"] - item["metadata"]["original_deduction_rate"]
    for item in data if item.get("metadata", {}).get("enhanced", False)
) / enhanced_count if enhanced_count > 0 else 0

print(f"总样本数: {total}")
print(f"被增强样本数: {enhanced_count} ({enhanced_count/total*100:.1f}%)")
print(f"平均正确率提升: {avg_improvement*100:.1f}%")
```

### 可视化分析

```python
import pandas as pd
import matplotlib.pyplot as plt

# 读取对比表格
df = pd.read_csv("logs/deduction_comparison_YYYYMMDD_HHMMSS.csv", encoding="utf-8-sig")

# 绘制正确率提升分布
plt.figure(figsize=(10, 6))
plt.hist(df["正确率提升"], bins=20, edgecolor="black")
plt.xlabel("正确率提升")
plt.ylabel("样本数")
plt.title("改写后正确率提升分布")
plt.savefig("deduction_improvement_distribution.png")
plt.show()
```

---

## 故障排查

### 日志分析

```bash
# 查看最新日志
tail -f logs/math_pipeline_*.log

# 搜索错误
grep -i "error" logs/math_pipeline_*.log

# 搜索警告
grep -i "warning" logs/math_pipeline_*.log
```

### 调试模式

修改日志级别以获得更详细的输出：

```python
# main_math_pipeline.py
logging.basicConfig(
    level=logging.DEBUG,  # 从 INFO 改为 DEBUG
    ...
)
```

### 常见错误及解决

| 错误类型 | 可能原因 | 解决方案 |
|---------|---------|---------|
| JSON 解析失败 | 数据格式不正确 | 检查 JSONL 格式 |
| API 超时 | 网络问题或模型响应慢 | 增加超时设置或换模型 |
| 内存溢出 | 样本太多 | 减少 NUM_SAMPLES_TO_PROCESS |
| 轨迹验证失败 | 生成的轨迹不符合格式 | 检查并调整提示词 |

---

## 附录

### A. 提示词模板说明

| 提示词 | 用途 | 关键参数 |
|--------|------|---------|
| `STEP_SPLIT_PROMPT` | 拆分推理步骤 | `original_thought` |
| `STEP_CRITICALITY_ASSESSMENT_PROMPT` | 评估步骤关键性 | `problem_text`, `all_steps`, `current_step_text` |
| `STEP_QUALITY_ASSESSMENT_PROMPT` | 评估步骤质量 | `problem_text`, `previous_steps`, `current_step_text` |
| `STEP_REWRITE_PROMPT` | 改写步骤 | `problem_text`, `previous_steps`, `current_step_text` |
| `STEP_BY_STEP_GENERATION_PROMPT` | 生成新步骤 | `problem_text`, `prefix_steps` |
| `STEP_TO_NATURAL_FUSION_PROMPT` | 融合为自然轨迹 | `original_trajectory_structure`, `step_reasoning` |
| `ANSWER_VERIFICATION_PROMPT` | 验证答案 | `problem_text`, `ground_truth`, `prediction` |
| `STRUCTURE_VALIDATION_PROMPT` | 验证轨迹结构 | `original_output`, `candidate_output` |

### B. 配置参数完整列表

详见 `config.py`，主要参数：

- API 配置：`API_KEY`, `BASE_URL`
- 模型配置：`TEACHER_MODEL`, `JUDGE_MODEL`, `GENERATOR_MODEL`, `WEAK_MODEL`
- 评估参数：`DEDUCTION_TRIALS`, `REWRITE_SCORE_THRESHOLD`
- 正确率参数：`MIN_CORRECT_RATE_IMPROVEMENT`, `MIN_CORRECT_RATE_FOR_ADOPTION`, `PREFER_REWRITTEN_ON_TIE`
- 处理参数：`NUM_SAMPLES_TO_PROCESS`, `HIGH_QUALITY_GENERATION_ATTEMPTS`
- 断点参数：`ENABLE_CHECKPOINT`, `CHECKPOINT_FILE`, `CHECKPOINT_OUTPUT_DIR`
- 温度参数：`DEFAULT_TEMPERATURE`, `DEFAULT_MAX_TOKENS`

### C. 目录结构说明

```
step3_math_pipeline/
├── config.py                    # 全局配置文件
├── llm_client.py                # LLM 客户端（主流程）
├── llm_client_reasoning.py      # LLM 客户端（演绎推理）
├── prompts.py                   # 所有提示词模板
├── main_math_pipeline.py        # 主入口脚本
├── requirements.txt             # Python 依赖
├── README.md                    # 简要说明
├── 使用指南.md                  # 本文档
├── checkpoint.json              # 断点文件（运行时生成）
├── math_dataset/                # 输入数据目录
│   └── openr1_math_sft_default.jsonl
├── math_enhanced_dataset/       # 输出数据目录（自动创建）
│   └── math_sft_enhanced.jsonl
└── logs/                        # 日志目录（自动创建）
    ├── math_pipeline_*.log
    └── deduction_comparison_*.csv
```

### D. 相关资源

- **AgentRL 项目主页**：[项目根目录](../)
- **Step1 数据下载**：[step1_data_download/](../step1_data_download/)
- **Step2 代码增强**：[step2-devide-step/](../step2-devide-step/)
- **OpenAI API 文档**：https://platform.openai.com/docs

---

## 联系与反馈

如有问题或建议，请通过以下方式联系：

- 📧 Email：[您的邮箱]
- 💬 Issue：[GitHub Issues]
- 📝 文档：查看项目根目录的 README

---

**祝使用愉快！🎉**

_最后更新：2025-12-16_

