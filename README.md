# LLM Prompt Strategy Evaluator

A small, self-contained research harness that empirically measures how four
common **prompt-engineering strategies** affect the quality and latency of a
Large Language Model's answers across four different **task categories**.

Built by **Krishna Chaitanya Reddy Kothakapu** — GitHub:
[github.com/KC-Reddy](https://github.com/KC-Reddy)

---

## Project Purpose

"Prompt engineering" is often discussed anecdotally. This project turns it into
a reproducible experiment: it runs the *same* underlying tasks through four
different prompting strategies, scores every response with a transparent rubric,
and reports which strategy wins on accuracy and on speed — and where each
strategy helps or hurts.

The model under test is **Claude Sonnet 4.6** (`claude-sonnet-4-6`) via the
Anthropic API.

---

## Experimental Design

We vary two independent variables and measure two dependent variables.

**Strategies (4):**

| Strategy     | What it does                                                            |
|--------------|-------------------------------------------------------------------------|
| `zero_shot`  | Ask the question directly — no examples, no extra guidance.             |
| `few_shot`   | Prepend 2-3 worked examples from the same category.                     |
| `cot`        | Chain of Thought — instruct the model to reason "step by step."         |
| `structured` | Ask for a strict JSON object (`{"answer": ...}`) as the output.         |

**Categories (4):**

| Category         | Task                                                            |
|------------------|-----------------------------------------------------------------|
| `factual_qa`     | Closed-form factual questions (e.g. "Capital of Australia?").    |
| `reasoning`      | Simple math / logic word problems.                              |
| `summarization`  | Condense a short paragraph into one sentence.                   |
| `classification` | Sentiment classification (positive / negative / neutral).       |

**The headline design:**

> **4 strategies × 4 categories × 5 test cases = 20 experiments per strategy**
> (80 individual API calls in total — 20 test cases, each run under all 4 strategies)

**Dependent variables measured:**

- `score` — a correctness signal in `[0.0, 1.0]`.
- `response_time` — wall-clock latency of each API call, in seconds.

**Scoring rubric (intentionally simple and transparent):**

- `factual_qa` / `reasoning` → exact/substring match against the expected answer
  (normalized for case and punctuation).
- `summarization` → fraction of expected keywords present in the summary.
- `classification` → whether the expected sentiment label appears in the output.

For the `structured` strategy, the scorer first extracts the `answer` field from
the returned JSON, then applies the same category rubric — so all four strategies
are scored on equal footing.

---

## Project Structure

```
prompt-strategy-evaluator/
├── evaluator.py          # Test cases, prompt builders, API call, scoring
├── run_experiment.py     # Runs every (case x strategy), writes results.csv
├── analyze_results.py    # Pivot table + 3 charts + console summary
├── requirements.txt      # anthropic, pandas, matplotlib, seaborn
├── README.md
├── .gitignore
└── results/              # Generated charts (created on analysis)
```

---

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your Anthropic API key

PowerShell (Windows):

```powershell
$env:ANTHROPIC_API_KEY="sk-ant-..."
```

bash / zsh:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

### 3. Run the experiment (makes real API calls — costs money)

```bash
python run_experiment.py
```

This prints live progress and writes **`results.csv`** with columns:
`test_id, category, strategy, input, response, score, response_time`.

### 4. Analyze and visualize

```bash
python analyze_results.py
```

This prints a pivot table + summary to the console and writes three PNGs into
`results/`:

- `accuracy_by_strategy.png` — bar chart of overall accuracy by strategy.
- `heatmap_by_category.png` — heatmap of strategy × category performance.
- `response_time_by_strategy.png` — average latency by strategy.

---

## What the Findings Show

Once you run the experiment, the analysis surfaces patterns such as:

- **Chain of Thought (`cot`)** typically boosts accuracy on `reasoning` tasks —
  the model's intermediate steps reduce arithmetic mistakes — but adds the most
  latency, because it generates more tokens before answering.
- **Few-shot (`few_shot`)** tends to help `classification` and `summarization`
  by anchoring the model to the desired output format.
- **Zero-shot (`zero_shot`)** is the fastest and is often already strong on
  simple `factual_qa`, where reasoning scaffolding adds little.
- **Structured (`structured`)** trades a little flexibility for machine-readable,
  consistent output, which is valuable when answers feed a downstream pipeline.

The exact numbers depend on the model and the run; the heatmap is the quickest
way to read "which strategy for which category."

---

## Tech Stack

- **Python 3**
- **[anthropic](https://pypi.org/project/anthropic/)** — official Anthropic SDK
  (Claude Sonnet 4.6, `claude-sonnet-4-6`)
- **pandas** — results aggregation and pivot tables
- **matplotlib** + **seaborn** — visualizations
- Standard library: `csv`, `json`, `re`, `time`, `os`

---

## Notes & Limitations

- The scoring rubric is deliberately simple. It rewards the *presence* of the
  correct answer/keywords and is lenient about surrounding prose. A more
  sophisticated setup might use an LLM-as-judge or semantic similarity.
- Each cell is a single sample. For statistically robust claims, run multiple
  trials per cell and report variance.
- Results vary between runs because LLM outputs are not fully deterministic.
