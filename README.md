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
# Run with GPT-4.1
uv run inspect eval evals/cryptics_eval.py --model openrouter/openai/gpt-4.1 --limit 100

# Run with Claude Sonnet 4.5
uv run inspect eval evals/cryptics_eval.py --model openrouter/anthropic/claude-sonnet-4.5 --limit 100

# Run with Gemini 3 Flash
uv run inspect eval evals/cryptics_eval.py --model openrouter/google/gemini-3-flash-preview --limit 100
```

### Available models via OpenRouter

Use the `openrouter/` prefix followed by the model identifier:

| Category | Model | Inspect AI model string |
|----------|-------|-------------------------|
| Reasoning Large | GPT-5.2 Pro | `openrouter/openai/gpt-5.2-pro` |
| Reasoning Large | Claude Opus 4.5 | `openrouter/anthropic/claude-opus-4.5` |
| Reasoning Large | Gemini 3 Pro | `openrouter/google/gemini-3-pro-preview` |
| Non-Reasoning Large | GPT-4.1 | `openrouter/openai/gpt-4.1` |
| Non-Reasoning Large | Claude Sonnet 4.5 | `openrouter/anthropic/claude-sonnet-4.5` |
| Non-Reasoning Large | Gemini 3 Flash | `openrouter/google/gemini-3-flash-preview` |
| Small | GPT-5 Nano | `openrouter/openai/gpt-5-nano` |
| Small | Claude Haiku 4.5 | `openrouter/anthropic/claude-haiku-4.5` |
| Small | Gemini 2.5 Flash Lite | `openrouter/google/gemini-2.5-flash-lite` |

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
uv run inspect eval evals/cryptics_eval.py@cryptics_short_answers --model openrouter/openai/gpt-4.1 --limit 100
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
  --model openrouter/openai/gpt-4.1 \
  --model openrouter/anthropic/claude-sonnet-4.5 \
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
uv run python scripts/run_model_comparison.py --limit 100 --models gpt-5.2-pro claude-opus gemini-3-pro --seed 123

# Use a different seed (default: 42)
uv run python scripts/run_model_comparison.py --limit 100 --seed 123
```

**Note:** The `--seed` parameter (passed as `--sample-shuffle` to Inspect) shuffles samples with a fixed seed, ensuring all models are evaluated on the **exact same samples**, making comparisons fair.

### Analyze and visualize results

After running evals, analyze the results using the manifest file:

```bash
# Analyze a comparison run
uv run python scripts/analyze_results.py --manifest results/comparison_20260121_123456.json

# Save plot to file
uv run python scripts/analyze_results.py --manifest results/comparison.json --output results/comparison.png

# Export raw data to CSV
uv run python scripts/analyze_results.py --manifest results/comparison.json --export-csv results/data.csv
```

The analysis compares:
- **Reasoning vs non-reasoning models** (e.g., GPT-5.2 Pro vs GPT-4.1)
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
