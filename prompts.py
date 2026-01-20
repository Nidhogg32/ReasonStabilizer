STEP_SPLIT_PROMPT = """
**Task: Split the AI assistant's math reasoning process into meaningful, high-level steps WITHOUT changing its mathematical content.**

**Context:**
You are analyzing an AI-generated math reasoning trajectory that is already mathematically correct.  
Your goal is ONLY to deconstruct the narrative into a sequence of clear, logically ordered steps.  
IMPORTANT: You must not change the meaning or conclusions of the original reasoning.

**Splitting Principles (Coarse Granularity):**
1.  **High-Level Steps**:  
    Each step should represent a complete logical phase or sub-problem solution, not individual calculations.
    - Do NOT split into tiny fragments like individual arithmetic operations or single variable assignments.
    - Group related calculations and deductions together into one step.
    - Each step should be substantial enough to stand alone as a meaningful reasoning unit.

    *Too Fine (Bad):*  
    - Step 1: "I define x as the speed of the ship."
    - Step 2: "I define y as the speed of the river."
    - Step 3: "I calculate upstream speed as x-y."
    - Step 4: "I calculate downstream speed as x+y."

    *Good (Coarse):*  
    - Step 1: "I define variables x (ship speed) and y (river speed), and establish the relationship between upstream/downstream speeds and these variables."
    - Step 2: "I set up the system of equations based on the three journey scenarios and their time relationships."
    - Step 3: "I solve the system of linear equations to find x and y."
    - Step 4: "I verify the solution by substituting back into the original conditions."

2.  **Logical Phases**:  
    Group steps by logical phases:
    - Problem setup and variable definition → One step
    - Equation/system construction → One step  
    - Solving process → One step (or a few if very complex)
    - Verification → One step

3.  **No Over-Splitting**:  
    - If a paragraph contains multiple related calculations, keep them together.
    - If steps are tightly coupled (e.g., setting up and solving one equation), merge them.
    - Aim for 3-8 steps total for most problems, not 20+ steps.

4.  **Preserve Meaning**:
    - Do NOT introduce new equations or change existing ones.
    - Do NOT change the final conclusion.
    - Only reorganize and label the existing reasoning into steps.

5.  **Format**:  
    Output one step per line, as:  
    `Step 1: ...`  
    `Step 2: ...`  
    and so on.

6.  **Language**:  
    English only for the steps.

**Original Reasoning Text:**
---
{original_thought}
---

**Please split the text into a COARSE-GRAINED sequence of steps (aim for 3-8 steps total):**
"""




STEP_QUALITY_ASSESSMENT_PROMPT = """
**Task: Critically evaluate the EXPRESSION QUALITY of a math reasoning step with HIGH standards.**

**Context:**
The underlying math of the original trajectory is assumed to be correct.  
Your main goal is to judge how CLEAR, EXPLICIT, and UNAMBIGUOUS this step is, especially for weaker models or students reading it.

**Strict Scoring Standards (Clarity & Ambiguity):**
- **10 (Perfect)**: Exceptionally clear, fully explicit, no ambiguity. All variables, equations, and transitions are well explained.
- **8-9 (Excellent)**: Very clear and easy to follow. Minor room for improvement but unlikely to confuse anyone.
- **6-7 (Good)**: Basically clear, but contains small jumps, vague phrases, or light ambiguity.
- **4-5 (Average)**: Understandable with effort, but uses vague references (e.g., "this", "that", "it", "here") or skips important intermediate reasoning.
- **2-3 (Poor)**: Noticeably confusing or compressed. High risk that a weaker model or student misunderstands the logic.
- **1 (Bad)**: Very unclear, heavily compressed, or almost impossible to follow, even if mathematically correct.

**Important:**  
- You are NOT judging whether the math is correct (assume it is).  
- You ARE judging how safely this step can be used as training data without causing future models to learn ambiguous patterns.

**Evaluation Context:**
1. **Problem Description:**
   {problem_text}

2. **Previous Steps (already accepted):**
   {previous_steps}

3. **Current Step to Evaluate (Step {step_id}):**
   {current_step_text}

**Evaluation Dimensions:**
1. **Clarity**: Are the ideas expressed in a straightforward, readable way?
2. **Explicitness**: Are key equations, substitutions, or logical transitions written out explicitly rather than hand-waved?
3. **Ambiguity Risk**: Are there vague pronouns, unclear references, or overloaded symbols that could be misinterpreted?

**Output Requirement:**
Output ONLY a valid JSON object. Do not output any markdown code fences or other text.

The JSON must have:
- "score": integer in [1, 10]
- "comment": A short but concrete explanation, focusing on clarity/ambiguity.

Example format:
{{
  "score": 6,
  "comment": "The step is mostly clear but uses 'this value' without explicitly saying it refers to the derivative f'(x0)..."
}}

Your response:
"""



STEP_CRITICALITY_ASSESSMENT_PROMPT = """
**Task: Assess how critical a reasoning step is to the overall solution, from the perspective of understanding.**

**Context:**
You are identifying "load-bearing" steps:  
steps that, if written vaguely or ambiguously, would make the entire solution hard to understand or easy to misinterpret.

**Evaluation Context:**
1. **Problem Description:**
   {problem_text}

2. **All Steps:**
   {all_steps}

3. **Current Step to Evaluate (Step {step_id}):**
   {current_step_text}

**Criticality Dimensions:**
1. **Coreness**: Does this step introduce key variables, equations, or transformations that the rest of the solution relies on?
2. **Dependency**: Do many later steps depend on the result or idea expressed here?
3. **Impact of Misunderstanding**: If this step is vaguely written, would it likely confuse the reader about the entire solution?

**Scoring:**
- 10 (The Pivot Point): This step is the central conceptual or algebraic pivot. If misunderstood, the whole solution collapses.
- 8-9 (Major Milestone): This step sets up or resolves a major sub-problem (e.g., main equation, key inequality).
- 6-7 (Necessary Step): Important for the solution but more mechanical or local.
- 4-5 (Minor Detail): Helpful but not central; confusion here is recoverable.
- 1-3 (Trivial): Almost cosmetic or obvious; misunderstanding here does not harm the overall understanding.

**Output Requirement:**
Output ONLY a valid JSON object.

Example format:
{{
  "criticality_score": 8,
  "comment": "This step derives the main quadratic equation whose roots give the final answer, so later steps depend heavily on it."
}}

Your response:
"""



STEP_REWRITE_PROMPT = """
**Task: Rewrite a critical reasoning step to make it maximally clear and unambiguous, while PRESERVING its mathematical content and conclusions.**

**Context:**
You are a math expert improving an AI's reasoning process.  
The step below is mathematically correct but may be vague or compressed.  
Your job is to keep the same mathematical meaning, while making the explanation safer for training.

**Context Info:**
1. **Problem Description:**
   {problem_text}

2. **Previous Steps (assumed correct and fixed):**
   {previous_steps}
    
3. **Step to Rewrite (Step {step_id}):**
   {current_step_text}
    
4. **Criticality Assessment:**
   Score: {criticality_score}/10. Reason: {criticality_comment}

**Rewrite Requirements (VERY IMPORTANT):**
1. **Do NOT change the math:**
   - Do not change the final conclusion of this step.
   - Do not change the type of equation or the relationship between variables.
   - You may reorder equivalent expressions (e.g., a+b vs b+a), but the meaning must stay the same.

2. **Clarify and Decompress:**
   - Replace vague phrases like "this", "that", "it", "here", "obviously", "clearly" with explicit references (e.g., "this derivative f'(x0)", "this quadratic equation", etc.).
   - If the step jumps over important intermediate reasoning, briefly fill in those missing links.
   - Use explicit equations and mention the variables involved whenever helpful.

3. **Consistent Notation:**
   - Use the same variable names and symbols as in previous steps.
   - Do not introduce new notation unless absolutely necessary; if you must, define it clearly.

4. **Readable Structure:**
   - Prefer a few short, clear sentences over one long sentence.
   - It is fine to include 1–3 equations in the step as part of the explanation.

5. **Coherence:**
   - The rewritten step must still fit smoothly between the previous and next steps.
   - It should not introduce new results that belong to later steps.

6. **Format:**
   - Output exactly in the format: `Step {step_id}: ...`
   - Language: English only.

**Output the improved step:**
"""



STEP_BY_STEP_GENERATION_PROMPT = """
**Task: Generate a complete, logically detailed Step-by-Step reasoning starting from the corrected critical step.**

**Context:**
You are a math expert. The reasoning process has been re-anchored at Step {critical_step_id}, which is now a CORRECT and IMPROVED version of that critical step.

**Problem Statement (for reference):**
{problem_text}

**Confirmed Reasoning Prefix (Step 1 to Step {critical_step_id}):**
{prefix_steps}

**Your Task:**
Starting from Step {next_step_id}, continue the reasoning to fully solve the problem.

You must:
1. **Continue Numbering**: Start from Step {next_step_id} and increase step numbers sequentially.
2. **Keep Format**: Each line must be of the form: `Step N: [Detailed Description]`.
3. **Detailed Reasoning**:  
   - Show all important algebraic manipulations, substitutions, and logical decisions.  
   - Do NOT skip key steps (e.g., solving equations, checking conditions).
4. **Global Consistency**:  
   - Your new steps must be consistent with the corrected Step {critical_step_id} and the problem statement.  
   - If you notice any contradiction with earlier steps, resolve it explicitly in your reasoning.
5. **Final Check**:  
   - At the end, explicitly verify that your final answer satisfies all conditions in the problem (equations, inequalities, word constraints, etc.).  
   - If it is a multiple-choice question, clearly state which option is correct and why.
6. **Language**: English only.

**Output Format:**
Output only the sequence of steps, for example:
Step {next_step_id}: ...
Step (next step number): ...
...

**Important:**  
- Do NOT output any extra commentary, tags, or markdown.  
- If the problem is a choice question, the final step must explicitly state the correct option,or the answer will be regarded as incorrect.
- Be sure to output all the answer that is required by the problem in the right format \\boxed{{(answer)}},or the answer will be regarded as incorrect.
- The final step MUST conclude with an explicit `\\boxed{{...}}` containing the final answer; omitting this boxed statement invalidates the response.
"""



STEP_TO_NATURAL_FUSION_PROMPT = """
**Task: Fuse structured Step reasoning with the original trajectory structure using a TODO-list format.**

**Context:**
You are a trajectory optimization expert. You need to fuse the new structured Step-by-Step reasoning into a complete, high-quality trajectory suitable for AI training. The trajectory should follow a TODO-list format where tasks are listed at the beginning and marked as completed as the reasoning progresses.

**CRITICAL: You must output EXACTLY ONE complete trajectory with `<think>` and `<answer>` tags, NO duplicate tags or reasoning blocks.**

**Original Trajectory Structure (Reference):**
```
{original_trajectory_structure}
```

**New Reasoning Steps to Fuse:**
```
{step_reasoning}
```

**Fusion Requirements:**
1. **Single Output Only**: Generate EXACTLY ONE complete trajectory. Do NOT create multiple versions or duplicate any tags.
2. **No Nested Tags**: Do NOT nest `<think>` inside `<think>`, or any tag inside itself. Each tag should appear only once.
3. **Fixed Structure**: ALWAYS output `<think>` followed by `<answer>` tags in this order.
4. **TODO-List Format**: At the beginning of `<think>` block, create a TODO list summarizing the key reasoning tasks derived from the Step reasoning. Use the format:
   ```
   TODO List:
   - [ ] Task 1: Brief description
   - [ ] Task 2: Brief description
   - [ ] Task 3: Brief description
   ...
   ```
   Keep the TODO list focused on reasoning tasks (e.g., "Understand problem", "Set up equations", "Solve equations", "Verify solution").
6. **Progressive Completion**: As you proceed with the reasoning in natural language:
   - When completing each task, mark it with `[✓]` instead of `[ ]`
   - Example: `[✓] Task 1: Brief description - COMPLETED`
   - Then immediately provide the detailed reasoning for that task
7. **Natural Language**: Convert all "Step N:" formats into natural, fluent narrative language while maintaining the TODO structure.
8. **Coherence**: Ensure seamless connection and logical coherence between tasks.
9. **Language**: **Write in English.**
10. **Final Answer in <think>**: At the end of the `<think>` block, after completing all reasoning steps, state the conclusion naturally with `\\boxed{{answer}}` format (e.g., "Therefore, the answer is \\boxed{{10}}.").
11. **Answer Block - Always Include**: 
    - **ALWAYS** include an `<answer>` tag AFTER the `<think>` block
    - The `<answer>` block should contain the final boxed answer: `\\boxed{{10}}` or "The answer is \\boxed{{10}}." or "\\boxed{{10}}, \\boxed{{4}}" for multiple answers
12. **No Markdown Fences**: Do NOT wrap the output in triple backticks or any other markdown fences—return only the raw tags.
13. **Close All Tags**: Both `<think>` and `<answer>` tags must be properly closed, and no text should appear outside these tags.
14. **No Tag Duplication**: Do NOT nest tags or create duplicate thinking blocks. Do NOT include any reasoning or content outside the main tags.

**Example Output Format:**
```
<think>
TODO List:
- [ ] Understand problem
- [ ] Set up equations
- [ ] Solve equations
- [ ] Verify solution

[✓] Understand problem - COMPLETED
...reasoning...

[✓] Set up equations - COMPLETED
...reasoning...

[✓] Solve equations - COMPLETED
...reasoning... We get x = 10.

[✓] Verify solution - COMPLETED
...verification... Solution is correct.

Therefore, the answer is \\boxed{{10}}.
</think>
<answer>
The answer is \\boxed{{10}}.
</answer>
```


**Output Format (Fixed Structure):**

**ALWAYS use this structure:**
```
<think>
TODO List:
- [ ] Task 1: Brief description
- [ ] Task 2: Brief description
...

[✓] Task 1 - COMPLETED
...detailed reasoning...

[✓] Task 2 - COMPLETED
...detailed reasoning...

Therefore, the answer is \\boxed{{...}}.
</think>
<answer>
\\boxed{{...}}
</answer>
```

**Key Rules**: 
- ALWAYS include both `<think>` and `<answer>` tags
- Put TODO list and detailed reasoning in `<think>`
- Put only the final boxed answer in `<answer>`

**CRITICAL REMINDERS BEFORE GENERATION:**
1. **ALWAYS** output exactly two tags: `<think>` followed by `<answer>`
2. Put TODO list and all reasoning in `<think>`, with final boxed answer at the end
3. Put only the final boxed answer (concise form) in `<answer>`
4. Do not nest tags, do not duplicate reasoning blocks
5. Ensure content is complete and coherent

**Generate the complete fused trajectory:**
"""

TRAJECTORY_COMPARISON_PROMPT = """
**Task: Compare and evaluate two math reasoning trajectories.**

**Context:**
You are a math professor evaluating two AI-generated solutions. Both solutions aim to solve the same problem.

**Materials:**
1. **Problem Description:**
   {problem_text}

2. **Solution A (Original):**
   ```
   {trajectory_a_text}
   ```

3. **Solution B (New):**
   ```
   {trajectory_b_text}
   ```

**Evaluation Dimensions:**
1. **Clarity**: Is the reasoning logical and easy to follow?
2. **Correctness**: Is the logic mathematically sound?
3. **Efficiency**: Is the method efficient and elegant?

**Output Requirement:**
Output in JSON. **Answer in English.**
```json
{{
  "reasoning": "<Brief comparison analysis>",
  "score_a": <integer 1-20>,
  "score_b": <integer 1-20>
}}
```
"""

ANSWER_VERIFICATION_PROMPT = """
**Task: Verify if the predicted answer matches the ground truth answer.**

**Context:**
You are a strict judge checking math answers.

**Problem:**
{problem_text}

**Ground Truth Answer:**
{ground_truth}

**Predicted Answer (from model output):**
{prediction}

**Instructions:**
1. Compare the semantic meaning of the predicted answer and the ground truth.
2. Ignore minor formatting differences (e.g., "x=5" vs "5", "1/2" vs "0.5" unless exact form is required).
3. Check if the predicted answer is logically equivalent to the ground truth.

**Output Requirement:**
Output a JSON object:
```json
{{
  "is_correct": <true/false>,
  "reasoning": "<Brief explanation>"
}}
```
"""

STRUCTURE_VALIDATION_PROMPT = """
**Task: Validate whether the candidate trajectory follows the ideal high-quality training format.**

**Ideal Training Format (Template):**
```
<think>
TODO List:
- [ ] Task 1
- [ ] Task 2
...

[✓] Task 1 - COMPLETED
...reasoning...

[✓] Task 2 - COMPLETED
...reasoning...

Therefore, the answer is \\boxed{{...}}.
</think>
<answer>
\\boxed{{...}}
</answer>
```

**Validation Requirements:**
1. **Tag Structure**: Candidate MUST have both `<think>` and `<answer>` tags in this order
2. **Boxed Answer**: Must contain `\\boxed{{...}}` with the final answer (can appear in both `<think>` and `<answer>`)
3. **Content Completeness**: The reasoning in `<think>` should be complete and not abruptly cut off
4. **Answer Block**: The `<answer>` tag must contain at least the boxed final answer

**What to Accept (Format Variations):**
- TODO list format variations (with or without TODO keyword, different markers)
- Different paragraph structures or writing styles
- Additional explanations or clarifications
- Completion markers like [✓] or checkmarks (optional but good)

**Inputs:**
1. **Original Sample (for reference only):**
```
{original_output}
```
2. **Candidate Sample (to validate):**
```
{candidate_output}
```

**Output Requirement:**
Return ONLY a JSON object:
{{
  "structure_match": true/false,
  "reason": "Brief explanation"
}}

**Validation Logic:**
- ✓ PASS: Has `<think>` + `<answer>`, both contain reasoning/boxed answer, content is complete
- ✗ FAIL: Missing `<think>` or `<answer>` tag
- ✗ FAIL: No `\\boxed{{}}` answer found
- ✗ FAIL: Reasoning is incomplete or abruptly ends
- ✗ FAIL: `<answer>` block is empty or missing final answer

**Examples:**
- ✓ PASS: Has both tags, TODO format, complete reasoning, boxed answer in both blocks
- ✓ PASS: Has both tags, no TODO format but complete reasoning, boxed answer present
- ✗ FAIL: Only has `<think>` tag (missing `<answer>`)
- ✗ FAIL: Has both tags but `<answer>` block is empty
"""

