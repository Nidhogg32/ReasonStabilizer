import os
import json
import re
import logging
import fractions
import csv
from datetime import datetime
from typing import List, Dict, Any

from llm_client import LLMClient
from llm_client_reasoning import LLMClientReasoning
from config import (TEACHER_MODEL, JUDGE_MODEL, GENERATOR_MODEL, WEAK_MODEL, 
                    DEDUCTION_TRIALS, REWRITE_SCORE_THRESHOLD, NUM_SAMPLES_TO_PROCESS,
                    MIN_CORRECT_RATE_IMPROVEMENT, MIN_CORRECT_RATE_FOR_ADOPTION,
                    HIGH_QUALITY_GENERATION_ATTEMPTS, PREFER_REWRITTEN_ON_TIE,
                    ENABLE_CHECKPOINT, CHECKPOINT_FILE, CHECKPOINT_OUTPUT_DIR)

STEP_REASONING_BOXED_RETRIES = 2
import prompts

# --- 全局客户端初始化 ---
llm_client = LLMClient()  # 用于主流程：拆分、评估、改写等
llm_client_reasoning = LLMClientReasoning()  # 用于演绎推理轨迹生成

# --- 日志配置 ---
def setup_logging():
    """设置日志，同时输出到控制台和文件。"""
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"math_pipeline_{timestamp}.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"日志文件已创建: {log_file}")
    logger.info(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("="*70)
    
    return logger, log_file

# 全局logger
logger = None
# 全局的对比表格文件名（在主函数开始时初始化）
comparison_csv_file = None

def log_info(msg: str):
    """统一的日志输出函数，同时输出到控制台和日志文件。"""
    if logger:
        logger.info(msg)
    else:
        print(msg)

# --- 演绎正确率对比表格 ---
def init_comparison_csv(output_dir: str = "logs"):
    """初始化演绎正确率对比表格文件。"""
    global comparison_csv_file
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    comparison_csv_file = os.path.join(output_dir, f"deduction_comparison_{timestamp}.csv")
    
    # 创建文件并写入表头
    with open(comparison_csv_file, 'w', encoding='utf-8-sig', newline='') as f:
        fieldnames = [
            '样本索引', '问题摘要', '标准答案',
            '原始正确率', '原始正确数', '原始总数',
            '改写后正确率', '改写后正确数', '改写后总数',
            '正确率提升', '改写步骤ID', '决策结果', '生成方式', '时间戳'
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
    
    return comparison_csv_file

def save_deduction_comparison(comparison_data: Dict[str, Any]):
    """保存改写前后的演绎正确率对比数据到CSV表格。"""
    global comparison_csv_file
    
    if not comparison_csv_file:
        # 如果未初始化，则进行初始化
        init_comparison_csv()
    
    with open(comparison_csv_file, 'a', encoding='utf-8-sig', newline='') as f:
        fieldnames = [
            '样本索引', '问题摘要', '标准答案',
            '原始正确率', '原始正确数', '原始总数',
            '改写后正确率', '改写后正确数', '改写后总数',
            '正确率提升', '改写步骤ID', '决策结果', '生成方式', '时间戳'
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow(comparison_data)
    
    return comparison_csv_file

# --- 数据加载 ---
def load_data(file_path: str, num_samples: int) -> List[Dict[str, Any]]:
    """从jsonl文件加载数据。"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"数据文件未找到: {file_path}")
    
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= num_samples:
                break
            if line.strip():
                data.append(json.loads(line))
    return data

# --- 轨迹解析 ---
def parse_trajectory(output: str) -> Dict[str, str]:
    """使用正则表达式解析原始output，提取标签块。"""
    patterns = {
        'plan': r"<plan>(.*?)</plan>",
        'think': r"<(?:think|redacted_reasoning)>(.*?)</(?:think|redacted_reasoning)>",
        'answer': r"<answer>(.*?)</answer>",
        'boxed': r"\\boxed\{(.*?)\}"  # 也查找latex boxed答案
    }
    parsed = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, output, re.DOTALL)
        if match:
            parsed[key] = match.group(1).strip()
    return parsed

def split_steps(think_content: str, problem_text: str) -> List[str]:
    """调用LLM将<think>内容拆分为步骤。"""
    prompt = prompts.STEP_SPLIT_PROMPT.format(original_thought=think_content)
    response = llm_client.chat(prompt, model=TEACHER_MODEL)
    
    # 解析步骤
    steps = []
    for line in response.split("\n"):
        line = line.strip()
        if re.match(r"^Step \d+:", line):
            steps.append(line)
    return steps

def assess_criticality(steps: List[str], problem_text: str) -> List[Dict[str, Any]]:
    """调用LLM评估每个步骤的关键性（对整体解决方案的影响程度）。"""
    all_steps_text = "\n".join(steps)
    
    criticality_assessments = []
    for i, step_text in enumerate(steps):
        step_id = i + 1
        
        prompt = prompts.STEP_CRITICALITY_ASSESSMENT_PROMPT.format(
            problem_text=problem_text,
            all_steps=all_steps_text,
            step_id=step_id,
            current_step_text=step_text
        )
        
        raw_response = llm_client.chat(prompt, model=JUDGE_MODEL)
        try:
            json_str = re.search(r"\{.*\}", raw_response, re.DOTALL).group(0)
            criticality_data = json.loads(json_str)
            assessment = {
                'step_id': step_id,
                'text': step_text,
                'criticality_score': criticality_data.get('criticality_score', 0),
                'criticality_comment': criticality_data.get('comment', '')
            }
            criticality_assessments.append(assessment)
        except (json.JSONDecodeError, AttributeError):
            log_info(f"  [!] 评估步骤 {step_id} 关键性失败：无法解析JSON响应。")
            criticality_assessments.append({
                'step_id': step_id,
                'text': step_text,
                'criticality_score': 0,
                'criticality_comment': '关键性评估失败'
            })
    
    return criticality_assessments

def assess_quality_for_steps(assessments: List[Dict[str, Any]], problem_text: str, target_steps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """对指定的步骤进行质量评估。"""
    quality_assessments = []
    for step in target_steps:
        step_id = step['step_id']
        previous_steps = "\n".join([a['text'] for a in assessments if a['step_id'] < step_id])
        
        prompt = prompts.STEP_QUALITY_ASSESSMENT_PROMPT.format(
            problem_text=problem_text,
            previous_steps=previous_steps,
            step_id=step_id,
            current_step_text=step['text']
        )
        
        raw_response = llm_client.chat(prompt, model=JUDGE_MODEL)
        try:
            json_str = re.search(r"\{.*\}", raw_response, re.DOTALL).group(0)
            quality_data = json.loads(json_str)
            step['quality_score'] = quality_data.get('score', 0)
            step['quality_comment'] = quality_data.get('comment', '')
            quality_assessments.append(step)
        except (json.JSONDecodeError, AttributeError):
            log_info(f"  [!] 评估步骤 {step_id} 质量失败：无法解析JSON响应。")
            step['quality_score'] = 0
            step['quality_comment'] = '质量评估失败'
            quality_assessments.append(step)
    
    return quality_assessments

def rewrite_critical_step(assessments: List[Dict[str, Any]], problem_text: str) -> (Dict[str, Any], str):
    """
    找到最值得改写的步骤并调用LLM进行改写。
    选择逻辑：综合评估关键性和质量，计算"改写价值"分数，选择改写价值最高的步骤（分数最低者）。
    改写价值分数 = (10 - 关键性) * 质量
    即：分数越低，改写价值越大（关键性越高、质量越低）
    """
    # 筛选出有效关键性评分的步骤
    valid_assessments = [a for a in assessments if a.get('criticality_score', 0) > 0]
    if not valid_assessments:
        return None, None
    
    # 对所有有效步骤进行质量评估
    log_info("  [评估] 对所有关键步骤进行质量评估...")
    quality_assessments = assess_quality_for_steps(assessments, problem_text, valid_assessments)
    
    # 计算每个步骤的"改写价值"
    # 改写价值分数 = (10 - 关键性) * 质量
    # 越低的改写价值分数代表改写价值越大（优先改写）
    for step in quality_assessments:
        criticality = step.get('criticality_score', 10)
        quality = step.get('quality_score', 0)  # 默认高质量
        # 改写价值公式：(10 - 关键性) * 质量
        step['rewrite_value'] = (11 - criticality) * quality
        log_info(f"    Step {step['step_id']}: 关键性={criticality}, 质量={quality}, 改写价值分数={step['rewrite_value']:.1f}")
    
    # 筛选真正值得改写的步骤：只筛选关键性高(>=7)的步骤
    candidates = [
        step for step in quality_assessments 
        if step.get('criticality_score', 0) >= 7
    ]
    
    if not candidates:
        log_info("  [!] 没有找到符合条件的改写候选（需要关键性>=7）")
        # 如果没有符合严格条件的候选，使用所有步骤
        candidates = quality_assessments
    
    # 按改写价值分数排序（升序），选择分数最低的步骤（分数越低，改写价值越大）
    # 如果分数相同，按质量分数升序排列（优先改写质量差的）
    candidates.sort(key=lambda x: (x.get('rewrite_value', 0), x.get('quality_score', 0)))
    critical_step = candidates[0]
    
    log_info(f"  [选择] 最值得改写的步骤: Step {critical_step['step_id']} (关键性={critical_step.get('criticality_score', 0)}, 质量={critical_step.get('quality_score', 0)}, 改写价值分数={critical_step.get('rewrite_value', 0):.1f})")
    
    step_id = critical_step['step_id']
    previous_steps = "\n".join([a['text'] for a in assessments if a['step_id'] < step_id])

    prompt = prompts.STEP_REWRITE_PROMPT.format(
        problem_text=problem_text,
        previous_steps=previous_steps,
        step_id=step_id,
        current_step_text=critical_step['text'],
        score=critical_step.get('quality_score', 0),
        quality_comment=critical_step.get('quality_comment', ''),
        criticality_score=critical_step.get('criticality_score', 0),
        criticality_comment=critical_step.get('criticality_comment', '')
    )
    
    rewritten_step_text = llm_client.chat(prompt, model=TEACHER_MODEL)
    rewritten_step_text = rewritten_step_text.strip()
    
    return critical_step, rewritten_step_text

def extract_answer(text: str) -> str:
    """
    从文本中提取最终答案区域。
    1. 优先提取 <answer>...</answer> 标签内的完整内容。
    2. 如果没有标签，提取所有的 \\boxed{...} 内容拼接。
    3. 如果都没有，返回整个文本（以便后续尝试全文提取）。
    """
    # 1. 尝试 <answer> 标签
    match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if match:
        return match.group(1).strip()

    # 2. 提取所有 \\boxed{...} (支持嵌套)
    boxed_contents = extract_boxed_contents(text)
    if boxed_contents:
        return " ".join(boxed_contents)
        
    # 3. 如果没有特定格式，返回原文本作为后备
    return text

def extract_boxed_contents(text: str) -> List[str]:
    """返回文本中所有 \\boxed{...} 内的内容（不含盒子本身）。"""
    results = []
    start_search_idx = 0
    marker = "\\boxed{"
    marker_len = len(marker)
    while True:
        idx = text.find(marker, start_search_idx)
        if idx == -1:
            break
        balance = 1
        i = idx + marker_len
        while i < len(text) and balance > 0:
            if text[i] == '{':
                balance += 1
            elif text[i] == '}':
                balance -= 1
            i += 1
        if balance == 0:
            content = text[idx + marker_len: i - 1]
            results.append(content)
            start_search_idx = i
        else:
            start_search_idx = idx + marker_len
    return results

def extract_numbers_from_tex(s: str) -> List[float]:
    """
    从一段（可能含 LaTeX）的字符串中抽取所有数字，返回 float 列表，支持科学计数法。
    """
    def _normalize_tex_numbers(s: str) -> str:
        """把常见 LaTeX 写法转成更容易抽取数字的形式，包含科学计数法。"""
        
        # 0) 处理 LaTeX 科学计数法： a \times 10^{b} or a \cdot 10^{b}
        def sci_repl(m):
            base = m.group(1)   # a
            exp = m.group(2)    # b
            try:
                b = float(base)
                e = int(exp)
                val = b * (10 ** e)
                return str(val)
            except Exception:
                # 解析失败就原样返回，后面照常清洗
                return m.group(0)
        
        s = re.sub(r'(-?\d+(?:\.\d+)?)\s*\\(?:times|cdot)\s*10\^\{(-?\d+)\}', sci_repl, s)
        
        # 1) 处理 \frac{a}{b}
        def frac_repl(m):
            num = m.group(1)
            den = m.group(2)
            try:
                f = fractions.Fraction(num.strip(), den.strip())
                return str(float(f))  # 或 str(f) 保留为有理数
            except Exception:
                return f"({num}/{den})"
        
        # 处理多层嵌套分数，简单的循环处理
        for _ in range(3):
            s = re.sub(r'\\frac\{([^{}]+)\}\{([^{}]+)\}', frac_repl, s)
        
        # 2) 把 \mathrm{...}、\text{...} 等命令只保留里面内容
        s = re.sub(r'\\[a-zA-Z]+\{([^{}]*)\}', r'\1', s)
        
        # 3) 删除与数字无关的 LaTeX 杂项，只保留数字、小数点、负号、e/E 和空格
        s = re.sub(r'[^0-9\.\-\seE]', ' ', s)
        
        return s
    
    s_norm = _normalize_tex_numbers(s)
    sci_num_pattern = r'-?\d+(?:\.\d+)?(?:[eE][+\-]?\d+)?'
    nums = re.findall(sci_num_pattern, s_norm)
    
    result = []
    for x in nums:
        try:
            result.append(float(x))
        except ValueError:
            pass
    return result

OPTION_CHARS = set("ABCDEFGH")

def extract_boxed_content(text: str) -> str:
    """提取首个 \\boxed{...} 内的内容，若不存在则返回原文本。"""
    if not text:
        return ""
    marker = "\\boxed{"
    idx = text.find(marker)
    if idx == -1:
        return text
    balance = 1
    i = idx + len(marker)
    while i < len(text) and balance > 0:
        char = text[i]
        if char == '{':
            balance += 1
        elif char == '}':
            balance -= 1
        i += 1
    if balance == 0:
        return text[idx + len(marker):i - 1]
    return text

def is_option_ground_truth(gt: str) -> bool:
    """判断标准答案是否是单个选项字母（A-H）。"""
    if not gt:
        return False
    gt_clean = gt.strip().upper()
    return len(gt_clean) == 1 and gt_clean in OPTION_CHARS

def option_equal(gt: str, pred: str) -> bool:
    """只在 boxed 区域内查找选项字母，要求唯一且匹配标准答案。"""
    if not pred:
        return False
    gt_clean = gt.strip().upper()
    if not is_option_ground_truth(gt_clean):
        return False
    content = extract_boxed_content(pred or "")
    letters = re.findall(r'\b([A-H])\b', content.upper())
    unique_letters = {letter for letter in letters}
    return unique_letters == {gt_clean}

def numeric_equal_applicable(gt: str) -> bool:
    """标准答案包含数字时使用数值匹配逻辑。"""
    return bool(extract_numbers_from_tex(gt))

def _deduplicate_numbers(nums: List[float], tol: float = 1e-6) -> List[float]:
    """在给定容差下去重，保留首次出现的顺序。"""
    unique = []
    for n in nums:
        if not any(abs(n - existing) <= tol for existing in unique):
            unique.append(n)
    return unique

def numeric_equal(gt: str, pred: str, tol: float = 1e-6) -> bool:
    """比较数值集合是否一致（允许预测包含重复，但不能多出新数）。"""
    if not pred:
        return False
    gold_nums = extract_numbers_from_tex(gt)
    if not gold_nums:
        return False
    pred_nums = extract_numbers_from_tex(pred)
    if not pred_nums:
        return False
    gold_unique = _deduplicate_numbers(gold_nums, tol)
    pred_unique = _deduplicate_numbers(pred_nums, tol)
    if len(gold_unique) != len(pred_unique):
        return False
    matched = [False] * len(pred_unique)
    for g in gold_unique:
        found = False
        for i, p in enumerate(pred_unique):
            if not matched[i] and abs(g - p) <= tol:
                matched[i] = True
                found = True
                break
        if not found:
            return False
    return all(matched)

def llm_verify(problem_text: str, ground_truth: str, prediction: str) -> bool:
    """调用 LLM 做语义校验，无法解析则视为错误。"""
    prompt = prompts.ANSWER_VERIFICATION_PROMPT.format(
        problem_text=problem_text,
        ground_truth=ground_truth,
        prediction=prediction
    )
    raw_response = llm_client.chat(prompt, model=JUDGE_MODEL)
    try:
        json_str = re.search(r"\{.*\}", raw_response, re.DOTALL).group(0)
        data = json.loads(json_str)
        return bool(data.get('is_correct'))
    except (AttributeError, json.JSONDecodeError):
        log_info("  [!] LLM答案验证失败，回退为错误判定。")
        return False

def judge_answer(problem_text: str, ground_truth: str, prediction: str) -> bool:
    """
    统一的判分入口：优先按选择题→数值题→LLM 语义判断。
    """
    if not prediction:
        return False
    gt_clean = (ground_truth or "").strip()
    if is_option_ground_truth(gt_clean):
        return option_equal(gt_clean, prediction)
    if numeric_equal_applicable(gt_clean):
        return numeric_equal(gt_clean, prediction)
    return llm_verify(problem_text, ground_truth, prediction)

def generate_step_reasoning_with_boxed(prompt: str, model_to_use: str, use_reasoning_client: bool = False) -> str:
    """
    调用 LLM 生成结构化步骤，并确保包含 \\boxed{...} 形式的最终答案。
    如首次未包含，额外重试 STEP_REASONING_BOXED_RETRIES 次。
    
    Args:
        prompt: 提示词
        model_to_use: 模型名称
        use_reasoning_client: 是否使用演绎推理客户端（默认False使用主客户端）
    """
    client = llm_client_reasoning if use_reasoning_client else llm_client
    
    last_response = ""
    total_attempts = STEP_REASONING_BOXED_RETRIES + 1
    for attempt in range(1, total_attempts + 1):
        response = client.chat(prompt, model=model_to_use)
        if "\\boxed{" in response:
            return response
        last_response = response
        if attempt < total_attempts:
            log_info(f"  [!] 结构化步骤缺少 \\boxed{{}} 答案，重试 {attempt}/{total_attempts - 1} ...")
    return last_response

def fuse_step_reasoning(step_reasoning: str, original_trajectory: str, model_to_use: str) -> str:
    """
    将结构化步骤融合回原始轨迹结构，如缺失结果则自动补齐所有盒装答案。
    """
    original_structure = original_trajectory.strip()
    if not original_structure:
        original_structure = "<think>\n[...]\n</think>"
    
    fusion_prompt = prompts.STEP_TO_NATURAL_FUSION_PROMPT.format(
        original_trajectory_structure=original_structure,
        step_reasoning=step_reasoning
    )
    
    natural_trajectory = llm_client.chat(fusion_prompt, model=model_to_use)
    boxed_contents = extract_boxed_contents(step_reasoning)
    if "\\boxed{" not in natural_trajectory and boxed_contents:
        boxed_tail = "\n".join(f"\\boxed{{{content}}}" for content in boxed_contents)
        log_info("  [!] 融合结果缺少 \\boxed{}，已自动追加所有盒装答案以确保可提取。")
        natural_trajectory = f"{natural_trajectory.rstrip()}\n{boxed_tail}\n"
    return natural_trajectory

def validate_structure_with_ai(original_output: str, candidate_output: str) -> bool:
    """
    调用 LLM 判断新轨迹是否与原始训练结构保持一致。
    """
    prompt = prompts.STRUCTURE_VALIDATION_PROMPT.format(
        original_output=original_output,
        candidate_output=candidate_output
    )
    raw_response = llm_client.chat(prompt, model=JUDGE_MODEL)
    try:
        json_str = re.search(r"\{.*\}", raw_response, re.DOTALL).group(0)
        data = json.loads(json_str)
        is_match = bool(data.get('structure_match'))
        if not is_match:
            log_info(f"  [!] 结构校验失败：{data.get('reason', '无原因')}")
        return is_match
    except (AttributeError, json.JSONDecodeError):
        log_info("  [!] 结构校验响应解析失败，视为不通过。")
        return False

def generate_high_quality_trajectory(problem_text: str, steps: List[str],
                                     critical_step_id: int, rewritten_step: str,
                                     original_trajectory: str, ground_truth: str,
                                     max_attempts: int = HIGH_QUALITY_GENERATION_ATTEMPTS) -> str:
    """
    使用强模型生成符合要求的新轨迹，需满足：
    1) 答案正确
    2) 结构与训练格式一致
    未通过时重复生成，超过尝试次数返回 None。
    """
    attempts = max(1, max_attempts)
    prefix_steps = steps[:critical_step_id-1] + [rewritten_step]
    prefix_text = "\n".join(prefix_steps)
    for attempt in range(1, attempts + 1):
        log_info(f"  [生成-强模型] 正在尝试 {attempt}/{attempts} ...")
        
        step_gen_prompt = prompts.STEP_BY_STEP_GENERATION_PROMPT.format(
            problem_text=problem_text,
            prefix_steps=prefix_text,
            critical_step_id=critical_step_id,
            next_step_id=critical_step_id + 1
        )
        step_reasoning = generate_step_reasoning_with_boxed(step_gen_prompt, GENERATOR_MODEL)
        structured_prediction = extract_answer(step_reasoning)
        if not judge_answer(problem_text, ground_truth, structured_prediction):
            log_info(f"    [-] 结构化步骤答案错误，预测='{structured_prediction[:80]}'，继续重试。")
            continue
        
        candidate = fuse_step_reasoning(step_reasoning, original_trajectory, GENERATOR_MODEL)
        prediction = extract_answer(candidate)
        if not prediction:
            log_info("    [-] 自然语言轨迹无法提取答案，继续重试。")
            continue
        if not judge_answer(problem_text, ground_truth, prediction):
            log_info(f"    [-] 自然语言轨迹答案错误，预测='{prediction[:80]}'，继续重试。")
            continue
        if not validate_structure_with_ai(original_trajectory, candidate):
            log_info("    [-] 结构不匹配，继续重试。")
            continue
        log_info("    [+] 获得通过校验的高质量轨迹。")
        return candidate
    return None

def regenerate_trajectories_from_critical_step(problem_text: str, original_steps: List[str], 
                                             critical_step_id: int, rewritten_step: str, 
                                             original_trajectory: str, num_paths: int = 3, 
                                             use_model: str = None, 
                                             skip_fusion: bool = False,
                                             use_reasoning_client: bool = False) -> List[str]:
    """从改写后的关键步骤开始，重新生成多条完整的推理轨迹。
    
    Args:
        skip_fusion: 如果为True，只生成结构化步骤，不融合成自然语言（节省prompt，用于演绎评估）
        use_reasoning_client: 是否使用演绎推理客户端（默认False使用主客户端）
    """
    model_to_use = use_model if use_model else GENERATOR_MODEL
    prefix_steps = original_steps[:critical_step_id-1] + [rewritten_step]
    prefix_text = "\n".join(prefix_steps)
    
    # 构建提示
    new_outputs = []
    
    for _ in range(num_paths):
        # 步骤1：生成结构化步骤
        step_gen_prompt = prompts.STEP_BY_STEP_GENERATION_PROMPT.format(
            problem_text=problem_text,
            prefix_steps=prefix_text,
            critical_step_id=critical_step_id,
            next_step_id=critical_step_id + 1
        )
        step_reasoning = generate_step_reasoning_with_boxed(step_gen_prompt, model_to_use, use_reasoning_client=use_reasoning_client)
        
        # 步骤2：融合成自然语言（可选，演绎评估时跳过以节省成本）
        if skip_fusion:
            # 演绎评估时只需要结构化步骤即可提取答案
            new_outputs.append(step_reasoning)
        else:
            # 最终生成时才融合成自然语言TODO格式
            natural_trajectory = fuse_step_reasoning(step_reasoning, original_trajectory, model_to_use)
            new_outputs.append(natural_trajectory)
        
    return new_outputs

def evaluate_node_by_deduction(problem_text: str, steps: List[str], node_id: int,
                             node_content: str, original_trajectory: str,
                             ground_truth: str, num_trials: int = 3,
                             use_model: str = None) -> Dict[str, Any]:
    """通过生成完整路径并检查答案来评估节点（步骤）。"""
    model_to_use = use_model if use_model else WEAK_MODEL
    
    correct_count = 0
    trajectories = []
    
    log_info(f"    [演绎] 评估节点 {node_id} ({num_trials} 次试验)...")
    
    # 生成多条路径（演绎评估时跳过自然语言融合，节省prompt成本）
    # 使用专门的演绎推理客户端
    new_outputs = regenerate_trajectories_from_critical_step(
        problem_text, steps, node_id, node_content,
        original_trajectory, num_paths=num_trials, use_model=model_to_use,
        skip_fusion=True,  # 演绎评估只需要检查答案，不需要完整的自然语言轨迹
        use_reasoning_client=True  # 使用演绎推理专用客户端
    )
    
    for i, output in enumerate(new_outputs):
        prediction = extract_answer(output)
        is_correct = judge_answer(problem_text, ground_truth, prediction)
        
        log_info(f"      - 试验 {i+1}: 预测答案='{prediction[:100]}...' | 正确={is_correct}")

        trajectories.append({
            'output': output,
            'prediction': prediction,
            'is_correct': is_correct
        })
        
        if is_correct:
            correct_count += 1
            
    correct_rate = correct_count / num_trials if num_trials > 0 else 0.0
    
    return {
        'correct_rate': correct_rate,
        'correct_count': correct_count,
        'total_count': num_trials,
        'trajectories': trajectories
    }

# --- 断点恢复功能 ---
def save_checkpoint(sample_index: int, processed_samples: List[Dict[str, Any]], status_counts: Dict[str, int]):
    """保存断点信息。"""
    if not ENABLE_CHECKPOINT:
        return
    
    checkpoint_data = {
        'last_processed_index': sample_index,
        'status_counts': status_counts,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    try:
        with open(CHECKPOINT_FILE, 'w', encoding='utf-8') as f:
            json.dump(checkpoint_data, f, ensure_ascii=False, indent=2)
        
        # 保存已处理的数据
        os.makedirs(CHECKPOINT_OUTPUT_DIR, exist_ok=True)
        output_path = os.path.join(CHECKPOINT_OUTPUT_DIR, "math_sft_enhanced.jsonl")
        with open(output_path, 'w', encoding='utf-8') as f:
            for item in processed_samples:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    except Exception as e:
        log_info(f"  [!] 保存断点失败: {e}")

def load_checkpoint() -> Dict[str, Any]:
    """加载断点信息。"""
    if not ENABLE_CHECKPOINT or not os.path.exists(CHECKPOINT_FILE):
        return None
    
    try:
        with open(CHECKPOINT_FILE, 'r', encoding='utf-8') as f:
            checkpoint_data = json.load(f)
        
        # 加载已处理的数据
        processed_samples = []
        output_path = os.path.join(CHECKPOINT_OUTPUT_DIR, "math_sft_enhanced.jsonl")
        if os.path.exists(output_path):
            with open(output_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        processed_samples.append(json.loads(line))
        
        checkpoint_data['processed_samples'] = processed_samples
        return checkpoint_data
    except Exception as e:
        log_info(f"  [!] 加载断点失败: {e}")
        return None

def delete_checkpoint():
    """删除断点文件。"""
    if os.path.exists(CHECKPOINT_FILE):
        try:
            os.remove(CHECKPOINT_FILE)
            log_info(f"断点文件已删除: {CHECKPOINT_FILE}")
        except Exception as e:
            log_info(f"  [!] 删除断点文件失败: {e}")

def process_single_sample(sample: Dict[str, Any], sample_index: int = 0) -> Dict[str, Any]:
    """处理单个样本的完整流水线。"""
    problem_text = sample.get('problem', '') or sample.get('instruction', '') or sample.get('prompt', '')
    original_output = sample.get('response', '') or sample.get('output', '')
    ground_truth = sample.get('answer', '')  # 数学数据集中的标准答案
    
    if not problem_text or not original_output:
        log_info("  [!] 缺少问题或输出，跳过此样本。")
        return {"status": "skipped_missing_data", "original": sample}

    log_info(f"\n--- 处理样本 {sample_index} ---")
    
    # 1. 验证原始轨迹正确性
    original_pred = extract_answer(original_output)
    original_is_correct = judge_answer(problem_text, ground_truth, original_pred)
    log_info(f"  [检查] 原始正确性: {'✓' if original_is_correct else '✗'} (预测: {original_pred[:50]}, 标准答案: {ground_truth[:50]})")
    
    # 2. 拆分步骤
    log_info("\n--- 1. 解析与拆分步骤 ---")
    parsed = parse_trajectory(original_output)
    think_content = parsed.get('think', original_output)  # 如果没有标签，使用整个输出
    
    steps = split_steps(think_content, problem_text)
    log_info(f"  - 拆分得到 {len(steps)} 个步骤。")
    if not steps:
        log_info("  [!] 步骤拆分失败，跳过此样本。")
        return {"status": "skipped_split_failed", "original": sample}

    # 3. 评估关键性
    log_info("\n--- 2. 评估步骤关键性 ---")
    assessments = assess_criticality(steps, problem_text)
    for a in assessments:
        log_info(f"  - Step {a['step_id']}: 关键性={a.get('criticality_score', 0)}/10 | {a['text'][:60]}...")
    
    # 4. 选择并改写
    log_info("\n--- 3. 选择并改写最值得改写的步骤 ---")
    critical_step, rewritten_step_text = rewrite_critical_step(assessments, problem_text)
    
    if not critical_step:
        log_info("  - 未找到需要改写的步骤，或所有步骤评估失败。保留原始轨迹。")
        return {"status": "keep_original_no_step", "original": sample}
        
    rewrite_value = critical_step.get('rewrite_value', 0)
    if rewrite_value > REWRITE_SCORE_THRESHOLD:
        log_info(f"  - 最优改写价值分数({rewrite_value:.1f}) > {REWRITE_SCORE_THRESHOLD}，无需改写。保留原始轨迹。")
        log_info(f"    (关键性={critical_step.get('criticality_score', 0)}, 质量={critical_step.get('quality_score', 0)})")
        return {"status": "keep_original_high_score", "original": sample}

    log_info(f"  - 选中步骤：Step {critical_step['step_id']}")
    log_info(f"    关键性: {critical_step.get('criticality_score', 0)}/10 | 质量: {critical_step.get('quality_score', 0)}/10 | 改写价值: {rewrite_value:.1f}")
    log_info(f"  - 关键性评估: {critical_step.get('criticality_comment', '')[:100]}...")
    log_info(f"  - 质量评估: {critical_step.get('quality_comment', '')[:100]}...")
    log_info(f"  - 原文: {critical_step['text'][:80]}...")
    log_info(f"  - 改写后: {rewritten_step_text[:80]}...")

    # 5. 演绎评估
    log_info("\n--- 4. 演绎评估（基于答案正确率比较）---")
    log_info(f"  演绎次数: {DEDUCTION_TRIALS}")
    
    # 5.1 评估原始节点
    log_info(f"\n  [原始节点演绎]")
    original_step_content = critical_step['text']
    original_eval = evaluate_node_by_deduction(
        problem_text=problem_text,
        steps=steps,
        node_id=critical_step['step_id'],
        node_content=original_step_content,
        original_trajectory=original_output,
        ground_truth=ground_truth,
        num_trials=DEDUCTION_TRIALS
    )
    original_correct_rate = original_eval['correct_rate']
    log_info(f"  [原始节点] 正确率: {original_eval['correct_count']}/{original_eval['total_count']} = {original_correct_rate:.1%}")
    
    # 5.2 评估改写后节点
    log_info(f"\n  [改写节点演绎]")
    rewritten_eval = evaluate_node_by_deduction(
        problem_text=problem_text,
        steps=steps,
        node_id=critical_step['step_id'],
        node_content=rewritten_step_text,
        original_trajectory=original_output,
        ground_truth=ground_truth,
        num_trials=DEDUCTION_TRIALS
    )
    rewritten_correct_rate = rewritten_eval['correct_rate']
    log_info(f"  [改写节点] 正确率: {rewritten_eval['correct_count']}/{rewritten_eval['total_count']} = {rewritten_correct_rate:.1%}")

    log_info("\n--- 5. 最终决策（基于正确率比较） ---")
    log_info(f"  原始节点正确率: {original_correct_rate:.1%}")
    log_info(f"  改写节点正确率: {rewritten_correct_rate:.1%}")
    
    # 6. 决策
    # 判断是否应该采用改写节点
    should_use_rewritten = False
    
    if rewritten_correct_rate > original_correct_rate:
        # 改写节点明显更好
        log_info(f"  [决策] 改写节点正确率更高，采用改写。")
        should_use_rewritten = True
    elif rewritten_correct_rate == original_correct_rate:
        # 正确率相等，根据配置决定
        if PREFER_REWRITTEN_ON_TIE:
            log_info(f"  [决策] 正确率相等 ({rewritten_correct_rate:.1%})，配置为采用改写节点。")
            should_use_rewritten = True
        else:
            log_info(f"  [决策] 正确率相等 ({rewritten_correct_rate:.1%})，配置为保留原始轨迹。")
            should_use_rewritten = False
    else:
        # 改写节点更差
        log_info(f"  [决策] 改写节点正确率更低，保留原始轨迹。")
        should_use_rewritten = False
    
    if should_use_rewritten:
        log_info("\n--- 6. 强模型生成最终可用轨迹 ---")
        
        # 保存演绎正确率对比数据
        comparison_data = {
            '样本索引': sample_index,
            '问题摘要': problem_text[:100].replace('\n', ' '),
            '标准答案': ground_truth[:50].replace('\n', ' '),
            '原始正确率': f"{original_correct_rate:.1%}",
            '原始正确数': original_eval['correct_count'],
            '原始总数': original_eval['total_count'],
            '改写后正确率': f"{rewritten_correct_rate:.1%}",
            '改写后正确数': rewritten_eval['correct_count'],
            '改写后总数': rewritten_eval['total_count'],
            '正确率提升': f"{(rewritten_correct_rate - original_correct_rate):.1%}",
            '改写步骤ID': critical_step['step_id'],
            '决策结果': '待定',  # 先标记为待定，后面根据实际结果更新
            '生成方式': '待定',  # 先标记为待定，后面根据实际结果更新
            '时间戳': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        refined_output = generate_high_quality_trajectory(
            problem_text=problem_text,
            steps=steps,
            critical_step_id=critical_step['step_id'],
            rewritten_step=rewritten_step_text,
            original_trajectory=original_output,
            ground_truth=ground_truth
        )
        if refined_output:
            log_info("  [+] 获取满足答案与结构校验的轨迹，使用改写结果。")
            comparison_data['决策结果'] = '采用改写-高质量生成'
            comparison_data['生成方式'] = '强模型生成'
            csv_file = save_deduction_comparison(comparison_data)
            log_info(f"  [记录] 演绎正确率对比已保存到: {csv_file}")
            
            new_sample = sample.copy()
            # 替换response字段为新生成的轨迹，避免重复
            new_sample['response'] = refined_output
            # 如果有output字段，也一并更新
            if 'output' in new_sample:
                new_sample['output'] = refined_output
            return {"status": "use_refined_high_quality", "original": sample, "refined": new_sample}
        else:
            log_info("  [!] 强模型多次生成均未通过校验，回退到改写节点演绎结果。")
            fallback_structured_traj = None
            for traj in rewritten_eval['trajectories']:
                if traj.get('is_correct'):
                    fallback_structured_traj = traj['output']
                    break
            if fallback_structured_traj:
                log_info("      [+] 找到改写节点演绎阶段的正确轨迹（结构化步骤）。")
                log_info("      [融合] 将结构化步骤融合成自然语言轨迹以保证数据集格式一致...")
                
                # 将演绎阶段的结构化步骤融合成自然语言轨迹
                fallback_natural_traj = fuse_step_reasoning(
                    fallback_structured_traj, 
                    original_output, 
                    GENERATOR_MODEL
                )
                
                log_info("      [+] 融合完成，采用融合后的自然语言轨迹。")
                log_info("      [⚠️] 此样本使用演绎回退方式，已在对比表格中标记。")
                comparison_data['决策结果'] = '采用改写-演绎轨迹(已融合)'
                comparison_data['生成方式'] = '⚠️演绎回退'
                csv_file = save_deduction_comparison(comparison_data)
                log_info(f"  [记录] 演绎正确率对比已保存到: {csv_file}")
                
                new_sample = sample.copy()
                # 替换response字段为融合后的自然语言轨迹
                new_sample['response'] = fallback_natural_traj
                # 如果有output字段，也一并更新
                if 'output' in new_sample:
                    new_sample['output'] = fallback_natural_traj
                return {"status": "use_refined_deduction", "original": sample, "refined": new_sample}
            else:
                log_info("      [!] 改写节点演绎阶段无正确轨迹，暂保留原始轨迹。")
                # 虽然最终未采用，但仍然记录尝试改写的情况
                comparison_data['决策结果'] = '未采用-演绎无正确轨迹'
                comparison_data['生成方式'] = '未采用'
                csv_file = save_deduction_comparison(comparison_data)
                log_info(f"  [记录] 演绎正确率对比已保存到: {csv_file}")
    
    log_info("  [-] 保留原始轨迹。")
    return {"status": "keep_original", "original": sample}

def main():
    """主流水线函数。"""
    global logger, comparison_csv_file
    
    # 初始化日志
    logger, log_file = setup_logging()
    log_info(f"日志文件路径: {log_file}")
    
    # 初始化演绎正确率对比表格
    comparison_csv_file = init_comparison_csv()
    log_info(f"演绎正确率对比表格: {comparison_csv_file}")
    log_info("="*70)

    # 优先使用当前仓库内部的数据集路径，便于将 step3 独立成单仓库使用
    data_file = os.path.join("math_dataset", "openr1_math_sft_default.jsonl")
    # 如果本仓库下不存在，则兼容旧的 step1 下载路径
    if not os.path.exists(data_file):
        data_file = os.path.join("step1_data_download", "afm_datasets", "openr1_math_sft_default.jsonl")

    try:
        # 尝试加载断点，确定需要加载多少数据
        final_dataset = []
        status_counts = {}
        start_index = 0
        
        if ENABLE_CHECKPOINT:
            checkpoint = load_checkpoint()
            if checkpoint:
                start_index = checkpoint['last_processed_index'] + 1
                status_counts = checkpoint.get('status_counts', {})
                final_dataset = checkpoint.get('processed_samples', [])
                log_info(f"\n{'='*30} 从断点恢复 {'='*30}")
                log_info(f"上次处理时间: {checkpoint.get('timestamp', '未知')}")
                log_info(f"已处理样本数: {len(final_dataset)}")
                log_info(f"从第 {start_index + 1} 个样本继续处理")
                log_info(f"{'='*70}\n")
        
        # 根据断点位置加载数据：从起始位置加载 NUM_SAMPLES_TO_PROCESS 条
        # 这样可以支持分批处理（每次处理N条，下次接着处理N条）
        num_samples_to_load = start_index + NUM_SAMPLES_TO_PROCESS
        samples = load_data(data_file, num_samples=num_samples_to_load)
        log_info(f"成功加载 {len(samples)} 条样本（将处理第 {start_index + 1} 到第 {min(len(samples), num_samples_to_load)} 条）")
        
        # 记录本次实际处理的样本数（用于统计）
        samples_processed_this_run = 0
        
        for i in range(start_index, len(samples)):
            sample = samples[i]
            log_info(f"\n{'='*30} 处理样本 {i+1}/{len(samples)} {'='*30}")
            result = process_single_sample(sample, sample_index=i+1)
            
            # 统计状态
            status = result['status']
            status_counts[status] = status_counts.get(status, 0) + 1
            samples_processed_this_run += 1
            
            if result.get('refined'):
                final_dataset.append(result['refined'])
            else:
                final_dataset.append(result['original'])
            
            # 每处理完一条数据就保存断点
            save_checkpoint(i, final_dataset, status_counts)
            log_info(f"  [断点] 已保存到第 {i+1} 个样本")
                
        # 保存结果
        log_info(f"\n{'='*30} 实验完成 {'='*30}")
        log_info(f"总共处理了 {len(final_dataset)} 条样本（本次新增 {samples_processed_this_run} 条）。")
        log_info(f"最终数据集包含 {len(final_dataset)} 条样本。")
        
        # 统计采用改写轨迹的数量（统计所有历史记录）
        refined_count_total = sum(count for status, count in status_counts.items() if 'use_refined' in status)
        keep_count_total = sum(count for status, count in status_counts.items() if 'keep_' in status or 'skipped_' in status)
        
        # 输出统计信息
        log_info(f"\n【处理结果统计（累计）】")
        log_info(f"  - 采用改写轨迹: {refined_count_total} 个样本")
        log_info(f"  - 保留原始轨迹: {keep_count_total} 个样本")
        log_info(f"\n【详细状态分布（累计）】")
        for status, count in status_counts.items():
            log_info(f"  - {status}: {count} 个样本")
        
        # 提示演绎正确率对比表格位置
        log_info(f"\n【演绎正确率对比表格】")
        if refined_count_total > 0:
            log_info(f"  - 改写前后的演绎正确率对比数据已保存")
            log_info(f"  - 文件路径: {comparison_csv_file}")
            log_info(f"  - 共记录 {refined_count_total} 条改写样本的对比数据")
        else:
            log_info(f"  - 本次运行未采用任何改写轨迹，对比表格为空")
            log_info(f"  - 文件路径: {comparison_csv_file}")
        
        output_dir = "math_enhanced_dataset"
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, "math_sft_enhanced.jsonl")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for item in final_dataset:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                
        log_info(f"增强后的数据集已保存到: {output_path}")
        
        # 处理完成后保留断点文件，方便后续继续处理更多数据
        # 如果需要删除断点文件，请手动删除 checkpoint.json
        log_info(f"\n  [断点] 断点文件已保留: {CHECKPOINT_FILE}")
        log_info(f"  [提示] 如需从头开始处理，请手动删除断点文件")
        
        log_info(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        log_info("="*70)

    except FileNotFoundError as e:
        log_info(f"\n[错误] {e}")
    except Exception as e:
        log_info(f"\n[严重错误] 流水线发生意外中断: {e}")
        import traceback
        log_info(traceback.format_exc())

if __name__ == "__main__":
    main()
