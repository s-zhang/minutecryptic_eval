# MinuteCryptic Eval

An [Inspect AI](https://inspect.aisi.org.uk/) evaluation for measuring how well language models can solve cryptic crossword clues, using the [cryptics dataset](https://github.com/eigenfoo/cryptics).

## Setup

This project uses [uv](https://docs.astral.sh/uv/) for package management and [OpenRouter](https://openrouter.ai/) for unified model access.

### 1. Install dependencies

```bash
uv sync
```

### 2. Configure environment

Copy the example environment file and add your API key:

```bash
cp env.example .env
```

Edit `.env` and add your OpenRouter API key (get one at [openrouter.ai/keys](https://openrouter.ai/keys)):

```
OPENROUTER_API_KEY=sk-or-your-key-here
```

### 3. Prepare the dataset

1. Download the full `clues.csv` from [cryptics.georgeho.org](https://cryptics.georgeho.org)
2. Place it at `data/raw_cryptics_clues.csv`
3. Run the preprocessing script:

```bash
uv run python scripts/prepare_cryptics_eval_csv.py
```

This will create `data/cryptics_eval.csv` with canonicalized answers ready for evaluation.

## Running Evaluations

### Basic usage

```bash
# Run with GPT-4o
uv run inspect eval evals/cryptics_eval.py --model openrouter/openai/gpt-4o --limit 100

# Run with Claude 3.5 Sonnet
uv run inspect eval evals/cryptics_eval.py --model openrouter/anthropic/claude-3.5-sonnet --limit 100

# Run with Gemini
uv run inspect eval evals/cryptics_eval.py --model openrouter/google/gemini-pro-1.5 --limit 100
```

### Available models via OpenRouter

Use the `openrouter/` prefix followed by the model identifier:

| Model | Inspect AI model string |
|-------|-------------------------|
| GPT-4o | `openrouter/openai/gpt-4o` |
| GPT-4 Turbo | `openrouter/openai/gpt-4-turbo` |
| Claude 3.5 Sonnet | `openrouter/anthropic/claude-3.5-sonnet` |
| Claude 3 Opus | `openrouter/anthropic/claude-3-opus` |
| Gemini 1.5 Pro | `openrouter/google/gemini-pro-1.5` |
| Llama 3.1 405B | `openrouter/meta-llama/llama-3.1-405b-instruct` |
| Mistral Large | `openrouter/mistralai/mistral-large` |

See [openrouter.ai/models](https://openrouter.ai/models) for the full list of available models.

### Available tasks

The eval includes several task variants:

| Task | Description |
|------|-------------|
| `cryptics_full_clue` | Main task: solve cryptic clues (default) |
| `cryptics_short_answers` | Filtered to 4-6 letter answers |
| `cryptics_medium_answers` | Filtered to 7-9 letter answers |
| `cryptics_long_answers` | Filtered to 10+ letter answers |
| `cryptics_common_words` | Common words (high frequency, easier) |
| `cryptics_rare_words` | Rare words (low frequency, harder) |
| `cryptics_obscure_words` | Obscure/unknown words (zero frequency, hardest) |

Run a specific task:

```bash
uv run inspect eval evals/cryptics_eval.py@cryptics_short_answers --model openrouter/openai/gpt-4o --limit 100
```

### Viewing results

```bash
uv run inspect view
```

This opens an interactive viewer to explore evaluation results.

## Comparing Multiple Models

### Quick comparison

```bash
# Run on multiple models
uv run inspect eval evals/cryptics_eval.py \
  --model openrouter/openai/gpt-4o \
  --model openrouter/anthropic/claude-3.5-sonnet \
  --limit 100

# View comparison
uv run inspect view
```

### Systematic model comparison

Run a full comparison matrix across models and difficulty levels:

```bash
# Preview what will run (dry run)
uv run python scripts/run_model_comparison.py --limit 100 --dry-run

# Run comparison with specific models
uv run python scripts/run_model_comparison.py --limit 100 --models gpt-5.2 gpt-4o claude --seed 123

# Use a different seed (default: 42)
uv run python scripts/run_model_comparison.py --limit 100 --seed 123
```

**Note:** The `--seed` parameter (passed as `--sample-shuffle` to Inspect) shuffles samples with a fixed seed, ensuring all models are evaluated on the **exact same samples**, making comparisons fair.

### Analyze and visualize results

After running evals, analyze the results:

```bash
# Print summary and show plots
uv run python scripts/analyze_results.py

# Save plot to file
uv run python scripts/analyze_results.py --output results/comparison.png

# Export raw data to CSV
uv run python scripts/analyze_results.py --export-csv results/data.csv
```

The analysis compares:
- **Thinking vs non-thinking models** (e.g., GPT-5.2 vs GPT-4o)
- **Model sizes** (frontier vs small/fast models)
- **Difficulty levels** (common words → rare → obscure)

## Project Structure

```
.
├── data/
│   ├── raw_cryptics_clues.csv   # Raw data (download manually)
│   └── cryptics_eval.csv        # Processed eval data (generated)
├── evals/
│   └── cryptics_eval.py         # Inspect AI task definitions
├── scripts/
│   └── prepare_cryptics_eval_csv.py  # Data preprocessing
├── env.example                  # Example environment file
├── .env                         # Your local env (git-ignored)
├── pyproject.toml               # Project dependencies
└── README.md
```

## Evaluation Details

### Scoring

The evaluation uses **exact match** scoring. Both the model output and ground truth answers are expected in canonical form:
- Uppercase letters only (A-Z)
- No spaces, hyphens, or punctuation
- Example: "ice cream" → `ICECREAM`

### System Prompt

The model is instructed to:
1. Output only the final answer
2. Use uppercase letters A-Z only
3. Remove spaces and hyphens from multi-word answers
4. Not include enumeration (e.g., "(6,4)") or explanations

## Data Source

The cryptics dataset is from [cryptics.georgeho.org](https://cryptics.georgeho.org), which aggregates cryptic crossword clues from various sources including The Times, The Guardian, and other publications.
