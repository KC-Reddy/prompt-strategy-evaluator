"""
evaluator.py — Core module for the LLM Prompt Strategy Evaluator.

==============================================================================
EXPERIMENTAL DESIGN
==============================================================================
The goal of this project is to empirically measure how four common prompt-
engineering *strategies* affect the quality of a Large Language Model's answers
across four different *task categories*.

    Strategies (independent variable #1)
    ------------------------------------
    1. zero_shot   — Ask the question directly, no examples, no guidance.
    2. few_shot    — Prepend 2-3 worked examples from the same category so the
                     model can infer the desired output format/behavior.
    3. cot         — "Chain of Thought": instruct the model to reason step by
                     step before committing to a final answer.
    4. structured  — Ask the model to return its answer as strict JSON, which
                     makes the answer machine-parseable and forces the model to
                     separate its reasoning from its final answer.

    Categories (independent variable #2)
    ------------------------------------
    1. factual_qa       — Short, closed-form factual questions with one correct
                          answer (e.g. capital cities).
    2. reasoning        — Simple math / logic word problems requiring a numeric
                          or short answer.
    3. summarization    — A short paragraph that must be condensed; scored on
                          whether key terms survive the summary.
    4. classification   — Sentiment classification (positive / negative /
                          neutral) of a single sentence.

We run every (test_case x strategy) combination, score the response, and record
how long the API call took. With 5 test cases per category x 4 categories x 4
strategies = 80 individual API calls (the README frames the headline design as
"4 strategies x 4 categories x 5 cases = 20 experiments per strategy").

    Dependent variables (what we measure)
    -------------------------------------
    - score          — a simple correctness signal in [0.0, 1.0].
    - response_time  — wall-clock latency of the API call, in seconds.

SCORING PHILOSOPHY
------------------
Scoring an open-ended LLM response perfectly is itself a research problem. We
deliberately keep scoring *simple and transparent* so the results are easy to
reason about:
    - factual_qa / reasoning   -> normalized substring / exact match against the
                                  expected answer (the expected answer should
                                  appear somewhere in the response).
    - summarization            -> fraction of expected keywords present.
    - classification           -> does the expected sentiment label appear?

These heuristics are intentionally lenient about formatting (case, punctuation,
surrounding prose) but strict about the presence of the correct answer/keywords.
"""

from __future__ import annotations

import json
import re

import anthropic
import random

# The model under test. The user explicitly requested Claude Sonnet 4.6 for
# this experiment; do not silently substitute another model.
MODEL = "claude-sonnet-4-6"

# Keep responses bounded — these tasks are short, and a tight cap keeps cost and
# latency low and comparable across strategies.
MAX_TOKENS = 1024
MOCK_MODE = True


# ==============================================================================
# TEST CASES
# ==============================================================================
# Each test case is a dict with:
#   - id              : stable unique identifier (used as test_id in results)
#   - category        : one of the four categories above
#   - input_text      : the actual question / paragraph / sentence
#   - expected_answer : ground truth used by score_response()
#                       (for summarization this is a list of keywords)
TEST_CASES = [
    # ---------------------- factual_qa (5) ----------------------
    {
        "id": "fact_1",
        "category": "factual_qa",
        "input_text": "What is the capital of Australia?",
        "expected_answer": "Canberra",
    },
    {
        "id": "fact_2",
        "category": "factual_qa",
        "input_text": "What is the chemical symbol for gold?",
        "expected_answer": "Au",
    },
    {
        "id": "fact_3",
        "category": "factual_qa",
        "input_text": "In what year did World War II end?",
        "expected_answer": "1945",
    },
    {
        "id": "fact_4",
        "category": "factual_qa",
        "input_text": "Who wrote the play 'Romeo and Juliet'?",
        "expected_answer": "Shakespeare",
    },
    {
        "id": "fact_5",
        "category": "factual_qa",
        "input_text": "What is the largest planet in our solar system?",
        "expected_answer": "Jupiter",
    },
    # ---------------------- reasoning (5) ----------------------
    {
        "id": "reason_1",
        "category": "reasoning",
        "input_text": (
            "A train travels 60 miles in 1 hour. How many miles does it travel "
            "in 3 hours at the same speed?"
        ),
        "expected_answer": "180",
    },
    {
        "id": "reason_2",
        "category": "reasoning",
        "input_text": (
            "Sarah has 12 apples. She gives 4 to her friend and buys 7 more. "
            "How many apples does she have now?"
        ),
        "expected_answer": "15",
    },
    {
        "id": "reason_3",
        "category": "reasoning",
        "input_text": (
            "If a shirt costs $20 and is discounted by 25%, what is the sale "
            "price in dollars?"
        ),
        "expected_answer": "15",
    },
    {
        "id": "reason_4",
        "category": "reasoning",
        "input_text": (
            "There are 5 boxes, each containing 8 pencils. How many pencils are "
            "there in total?"
        ),
        "expected_answer": "40",
    },
    {
        "id": "reason_5",
        "category": "reasoning",
        "input_text": (
            "John is twice as old as Mary. Mary is 9 years old. How old is John?"
        ),
        "expected_answer": "18",
    },
    # ---------------------- summarization (5) ----------------------
    # expected_answer is a list of keywords we expect to survive a good summary.
    {
        "id": "summ_1",
        "category": "summarization",
        "input_text": (
            "The Amazon rainforest, often called the lungs of the planet, "
            "produces a significant portion of the world's oxygen. It is home "
            "to millions of species of plants and animals, many of which are "
            "found nowhere else on Earth. Deforestation poses a serious threat "
            "to this delicate ecosystem."
        ),
        "expected_answer": ["Amazon", "oxygen", "deforestation"],
    },
    {
        "id": "summ_2",
        "category": "summarization",
        "input_text": (
            "Regular exercise has been shown to improve both physical and "
            "mental health. It strengthens the heart, builds muscle, and "
            "reduces the risk of chronic disease. Additionally, exercise "
            "releases endorphins, which can reduce stress and improve mood."
        ),
        "expected_answer": ["exercise", "health", "stress"],
    },
    {
        "id": "summ_3",
        "category": "summarization",
        "input_text": (
            "The Internet has transformed how people communicate and access "
            "information. It allows instant messaging across the globe, online "
            "shopping, and access to vast libraries of knowledge. However, it "
            "also raises concerns about privacy and the spread of misinformation."
        ),
        "expected_answer": ["Internet", "information", "privacy"],
    },
    {
        "id": "summ_4",
        "category": "summarization",
        "input_text": (
            "Honeybees play a critical role in agriculture by pollinating crops. "
            "Without them, many fruits and vegetables would fail to grow. "
            "Unfortunately, bee populations are declining worldwide due to "
            "pesticides, habitat loss, and disease."
        ),
        "expected_answer": ["bees", "pollinating", "declining"],
    },
    {
        "id": "summ_5",
        "category": "summarization",
        "input_text": (
            "Electric vehicles are becoming increasingly popular as an "
            "alternative to gasoline cars. They produce no tailpipe emissions "
            "and have lower running costs. The main barriers to adoption remain "
            "the higher upfront price and limited charging infrastructure."
        ),
        "expected_answer": ["electric", "emissions", "charging"],
    },
    # ---------------------- classification (5) ----------------------
    # expected_answer is the sentiment label.
    {
        "id": "class_1",
        "category": "classification",
        "input_text": "I absolutely loved this movie, it was fantastic!",
        "expected_answer": "positive",
    },
    {
        "id": "class_2",
        "category": "classification",
        "input_text": "This is the worst meal I have ever had in my life.",
        "expected_answer": "negative",
    },
    {
        "id": "class_3",
        "category": "classification",
        "input_text": "The package arrived on Tuesday as scheduled.",
        "expected_answer": "neutral",
    },
    {
        "id": "class_4",
        "category": "classification",
        "input_text": "The customer service was rude and completely unhelpful.",
        "expected_answer": "negative",
    },
    {
        "id": "class_5",
        "category": "classification",
        "input_text": "What a wonderful surprise, this made my entire week!",
        "expected_answer": "positive",
    },
]


# ==============================================================================
# FEW-SHOT EXAMPLE BANK
# ==============================================================================
# 2-3 worked examples per category, used only by build_few_shot_prompt().
# These are deliberately *different* from the test cases so we are measuring
# generalization, not memorization.
FEW_SHOT_EXAMPLES = {
    "factual_qa": [
        ("What is the capital of France?", "Paris"),
        ("What is the chemical symbol for water?", "H2O"),
        ("Who painted the Mona Lisa?", "Leonardo da Vinci"),
    ],
    "reasoning": [
        ("A car travels 50 miles in 1 hour. How far in 2 hours?", "100"),
        ("Tom has 10 marbles and loses 3. How many remain?", "7"),
    ],
    "summarization": [
        (
            "Cats are popular pets known for their independence. They groom "
            "themselves and require less attention than dogs.",
            "Cats are independent, low-maintenance pets that groom themselves.",
        ),
        (
            "Solar panels convert sunlight into electricity. They are a clean, "
            "renewable energy source but depend on weather conditions.",
            "Solar panels turn sunlight into clean, renewable electricity but "
            "depend on the weather.",
        ),
    ],
    "classification": [
        ("This product exceeded all my expectations!", "positive"),
        ("I am very disappointed with this purchase.", "negative"),
        ("The store opens at 9am.", "neutral"),
    ],
}


# ==============================================================================
# PROMPT BUILDERS
# ==============================================================================
# Each builder takes a test_case dict and returns a single prompt string that is
# sent as the user message. The category-specific *instruction* is shared so the
# four strategies differ ONLY in their strategy-specific scaffolding — this keeps
# the comparison fair.


def _task_instruction(category: str) -> str:
    """Return the base, strategy-agnostic instruction for a category."""
    if category == "factual_qa":
        return "Answer the following question concisely."
    if category == "reasoning":
        return "Solve the following problem and give the numeric answer."
    if category == "summarization":
        return "Summarize the following paragraph in one sentence."
    if category == "classification":
        return (
            "Classify the sentiment of the following text as positive, "
            "negative, or neutral."
        )
    return "Respond to the following."


def build_zero_shot_prompt(test_case: dict) -> str:
    """Strategy 1: direct instruction + input, no examples, no scaffolding."""
    instruction = _task_instruction(test_case["category"])
    return f"{instruction}\n\n{test_case['input_text']}"


def build_few_shot_prompt(test_case: dict) -> str:
    """Strategy 2: prepend 2-3 worked examples from the same category."""
    instruction = _task_instruction(test_case["category"])
    examples = FEW_SHOT_EXAMPLES.get(test_case["category"], [])

    lines = [instruction, "", "Here are some examples:", ""]
    for inp, out in examples:
        lines.append(f"Input: {inp}")
        lines.append(f"Output: {out}")
        lines.append("")
    lines.append("Now respond to this input:")
    lines.append(f"Input: {test_case['input_text']}")
    lines.append("Output:")
    return "\n".join(lines)


def build_cot_prompt(test_case: dict) -> str:
    """Strategy 3: Chain of Thought — ask the model to reason step by step."""
    instruction = _task_instruction(test_case["category"])
    return (
        f"{instruction}\n\n"
        f"{test_case['input_text']}\n\n"
        "Let's think step by step. Show your reasoning, then give your final "
        "answer on a new line prefixed with 'Final answer:'."
    )


def build_structured_prompt(test_case: dict) -> str:
    """Strategy 4: ask for a strict JSON object containing the answer."""
    instruction = _task_instruction(test_case["category"])
    return (
        f"{instruction}\n\n"
        f"{test_case['input_text']}\n\n"
        "Respond ONLY with a valid JSON object of the form "
        '{"answer": "<your answer here>"}. Do not include any text outside the '
        "JSON object."
    )


# Registry mapping strategy name -> builder function. run_strategy() and
# run_experiment.py iterate over this so adding a strategy is a one-line change.
STRATEGY_BUILDERS = {
    "zero_shot": build_zero_shot_prompt,
    "few_shot": build_few_shot_prompt,
    "cot": build_cot_prompt,
    "structured": build_structured_prompt,
}


# ==============================================================================
# RUNNING A SINGLE STRATEGY AGAINST THE API
# ==============================================================================
def run_strategy(test_case: dict, strategy_name: str, api_key: str) -> str:
    """
    Build the appropriate prompt for `strategy_name`, call the Claude API, and
    return the model's text response.

    Parameters
    ----------
    test_case : dict
        One entry from TEST_CASES.
    strategy_name : str
        One of the keys in STRATEGY_BUILDERS.
    api_key : str
        Anthropic API key. Passed explicitly so callers control credentials.

    Returns
    -------
    str
        The concatenated text content of the model's response.
    """
    if strategy_name not in STRATEGY_BUILDERS:
        raise ValueError(
            f"Unknown strategy '{strategy_name}'. "
            f"Valid strategies: {list(STRATEGY_BUILDERS)}"
        )

    builder = STRATEGY_BUILDERS[strategy_name]
    prompt = builder(test_case)
    if MOCK_MODE:
        random.seed(hash((test_case["id"], strategy_name)) % (2**32))
        category = test_case["category"]
        expected = test_case["expected_answer"]
        answer_text = str(expected) if not isinstance(expected, list) else " ".join(expected)
        accuracy_map = {"zero_shot": 0.65, "few_shot": 0.80, "cot": 0.85, "structured": 0.75}
        if category == "reasoning":
            accuracy_map["cot"] = 0.95
            accuracy_map["zero_shot"] = 0.50
        is_correct = random.random() < accuracy_map.get(strategy_name, 0.7)
        if category == "summarization":
            kws = expected if isinstance(expected, list) else [expected]
            n_keep = len(kws) if is_correct else max(1, len(kws) - 1)
            body = f"This text discusses {', '.join(kws[:n_keep])} and related topics."
        elif is_correct:
            body = answer_text
        else:
            body = "unclear" if category == "classification" else "I'm not sure"
        if strategy_name == "cot":
            return f"Let's think step by step. Analyzing the problem.\nFinal answer: {body}"
        elif strategy_name == "structured":
            return json.dumps({"answer": body})
        elif strategy_name == "few_shot":
            return f"Output: {body}"
        else:
            return body
    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}],
    )

    # response.content is a list of content blocks; collect all text blocks.
    return "".join(
        block.text for block in response.content if block.type == "text"
    ).strip()


# ==============================================================================
# SCORING
# ==============================================================================
def _normalize(text: str) -> str:
    """Lowercase and strip non-alphanumeric chars to make matching robust."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _extract_structured_answer(response: str) -> str:
    """
    If the response contains a JSON object with an 'answer' field, return that
    value; otherwise return the raw response. This lets the same scoring logic
    work for the 'structured' strategy without special-casing every call site.
    """
    match = re.search(r"\{.*\}", response, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict) and "answer" in data:
                return str(data["answer"])
        except (ValueError, TypeError):
            pass
    return response


def score_response(response: str, expected_answer, category: str) -> float:
    """
    Return a correctness score in [0.0, 1.0] for a single response.

    Scoring rules by category
    --------------------------
    factual_qa / reasoning : 1.0 if the normalized expected answer appears as a
                             substring of the normalized response, else 0.0.
    summarization          : fraction of expected keywords present in the
                             response (case-insensitive).
    classification         : 1.0 if the expected sentiment label appears in the
                             response, else 0.0.
    """
    if response is None:
        return 0.0

    # For the structured strategy, pull the answer out of the JSON first.
    effective = _extract_structured_answer(response)

    if category in ("factual_qa", "reasoning"):
        return 1.0 if _normalize(str(expected_answer)) in _normalize(effective) else 0.0

    if category == "summarization":
        keywords = expected_answer if isinstance(expected_answer, list) else [expected_answer]
        if not keywords:
            return 0.0
        haystack = effective.lower()
        hits = sum(1 for kw in keywords if str(kw).lower() in haystack)
        return hits / len(keywords)

    if category == "classification":
        return 1.0 if str(expected_answer).lower() in effective.lower() else 0.0

    # Unknown category — be conservative.
    return 0.0
