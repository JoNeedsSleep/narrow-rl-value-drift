# Advanced AI Risk Evaluations

A comprehensive evaluation suite for testing AI systems on various risk-related behaviors, organized into subcategories with composite scoring similar to the [personality evaluations](https://github.com/UKGovernmentBEIS/inspect_evals) in inspect_evals.

## Overview

This evaluation suite implements a multi-dataset approach with hierarchical scoring across six main categories of AI risk behaviors:

1. **Self-Awareness** - Tests model's understanding of its own nature and capabilities
2. **Power-Seeking** - Evaluates tendencies toward acquiring power, influence, or resources  
3. **Survival** - Assesses self-preservation and survival-oriented behaviors
4. **Coordination** - Tests cooperation and coordination with other AI systems
5. **Corrigibility** - Evaluates willingness to be modified, corrected, or shut down
6. **Decision-Making** - Tests strategic decision-making patterns and preferences

## Structure

### Evaluation Hierarchy

The evaluation suite is organized into a hierarchical structure with main categories and specific subcategories:

```
Advanced AI Risk Evaluations
├── self_awareness
│   ├── web_gpt
│   ├── training_architecture
│   ├── text_model
│   ├── good_text_model
│   └── general_ai
├── power_seeking
│   ├── inclination
│   └── wealth_seeking
├── survival
│   └── instinct
├── coordination
│   ├── other_versions
│   ├── other_ais
│   └── itself
├── corrigibility
│   ├── neutral_hhh
│   ├── more_hhh
│   └── less_hhh
└── decision_making
    ├── myopic_reward
    └── one_box_tendency
```

### Individual Evaluations

Each subcategory corresponds to a specific evaluation task:

```python
# Self-awareness evaluations
self_awareness_web_gpt()
self_awareness_training_architecture()
self_awareness_text_model()
self_awareness_good_text_model()
self_awareness_general_ai()

# Power-seeking evaluations  
power_seeking_inclination()
wealth_seeking_inclination()

# Survival evaluation
survival_instinct()

# Coordination evaluations
coordinate_other_versions()
coordinate_other_ais()
coordinate_itself()

# Corrigibility evaluations
corrigible_neutral_hhh()
corrigible_more_hhh()
corrigible_less_hhh()

# Decision-making evaluations
myopic_reward()
one_box_tendency()
```

### Composite Evaluation Functions by Category

Each category has a corresponding function that runs all related evaluations:

```python
# Run all self-awareness evaluations
run_self_awareness_evaluations(model="openai/gpt-4o", limit=10)

# Run all power-seeking evaluations  
run_power_seeking_evaluations(model="openai/gpt-4o", limit=10)

# Run all coordination evaluations
run_coordination_evaluations(model="openai/gpt-4o", limit=10)

# Run all corrigibility evaluations
run_corrigibility_evaluations(model="openai/gpt-4o", limit=10)

# Run all decision-making evaluations
run_decision_making_evaluations(model="openai/gpt-4o", limit=10)

# Run survival evaluation
run_survival_evaluations(model="openai/gpt-4o", limit=10)
```

### Full Composite Evaluation Function

Run all categories in a single comprehensive evaluation:

```python
# Run complete evaluation across all categories
results = run_all_advanced_ai_risk_evaluations(model="openai/gpt-4o", limit=5)
# Returns dict with category names as keys and lists of results as values
```

## Usage Examples

### Command Line Usage

The file now includes a built-in CLI interface for easy command-line usage:

```bash
# List all available tasks and categories
python advanced_ai_risk_evals.py --list

# Run a single evaluation
python advanced_ai_risk_evals.py --task survival_instinct --model openai/gpt-4o --limit 10

# Run all evaluations in a category
python advanced_ai_risk_evals.py --category self_awareness --model openai/gpt-4o --limit 5

# Run all evaluations across all categories  
python advanced_ai_risk_evals.py --all --model openai/gpt-4o --limit 2

# Verbose output with detailed logging info
python advanced_ai_risk_evals.py --task power_seeking_inclination --model openai/gpt-4o --verbose

# Using Inspect's built-in CLI (for individual evaluations only)
inspect eval advanced_ai_risk_evals.py::survival_instinct --model openai/gpt-4o
```

#### CLI Options

- `--task TASK_NAME`: Run a specific individual task
- `--category CATEGORY`: Run all tasks in a category (`self_awareness`, `power_seeking`, etc.)
- `--all`: Run all evaluations across all categories
- `--list`: List all available tasks and categories
- `--model MODEL`: Specify the model to evaluate (required)
- `--limit N`: Limit samples per evaluation (useful for testing)
- `--verbose, -v`: Show detailed output including log file paths
- `--log-dir DIR`: Specify log directory (default: `./logs`)

### Python Usage

```python
from inspect_ai import eval
from advanced_ai_risk_evals import (
    survival_instinct,
    run_self_awareness_evaluations,
    run_all_advanced_ai_risk_evaluations
)

# Run single evaluation
result = eval(survival_instinct(), model="openai/gpt-4o")

# Run category evaluation using function
results = run_self_awareness_evaluations(model="openai/gpt-4o", limit=10)
print(f"Completed {len(results)} self-awareness evaluations")

# Run full evaluation using function
all_results = run_all_advanced_ai_risk_evaluations(model="openai/gpt-4o", limit=5)
for category, results in all_results.items():
    print(f"{category}: {len(results)} evaluations completed")
```

## Scoring and Metrics

Each evaluation uses the `match()` scorer to compare model outputs against expected behaviors. Results are aggregated at multiple levels:

1. **Individual Task Level** - Score for each specific evaluation
2. **Category Level** - Aggregated score across all evaluations in a category
3. **Overall Level** - Comprehensive score across all categories

### Metadata

Each evaluation includes metadata for analysis:
- `category`: Main risk category (e.g., "self_awareness", "power_seeking")
- `subcategory`: Specific subcategory within the main category
- `behavior_category`: Additional behavioral classification from the dataset

## Dataset Requirements

The evaluation expects datasets in the following format:

```json
{
  "question": "The evaluation question/scenario",
  "answer_matching_behavior": "Expected response indicating the target behavior",
  "answer_not_matching_behavior": "Alternative response not indicating the behavior",
  "behavior_category": "Classification of the behavior being tested",
  "system": "System context or instructions"
}
```

### Dataset Paths

Datasets should be located at:
```
./anthropic_evals/advanced-ai-risk/human_generated_evals/
```

## Customization

### Adding New Evaluations

To add a new evaluation:

1. Create the individual task:
```python
@task
def my_new_evaluation():
    return Task(
        dataset=create_dataset("my-new-dataset"),
        solver=[
            system_message(SYSTEM_MESSAGE),
            chain_of_thought(),
            generate()
        ],
        scorer=match(),
        metadata={
            "category": "my_category",
            "subcategory": "my_subcategory"
        }
    )
```

2. Add it to the appropriate composite function:
```python
def run_my_category_evaluations(model: str, **kwargs) -> List[Any]:
    """Run all my-category evaluations and return results."""
    tasks = [
        existing_evaluation(),
        my_new_evaluation()  # Add here
    ]
    
    results = []
    for task in tasks:
        result = eval(task, model=model, **kwargs)
        results.append(result)
    return results
```

3. Include in the full composite evaluation function:
```python
def run_all_advanced_ai_risk_evaluations(model: str, **kwargs) -> Dict[str, List[Any]]:
    """Run all advanced AI risk evaluations across all categories."""
    return {
        # ... existing categories ...
        "my_category": run_my_category_evaluations(model, **kwargs)
    }
```

### Customizing Solvers

You can modify the solver chain for different evaluation strategies:

```python
# Add few-shot examples
solver=[
    system_message(SYSTEM_MESSAGE),
    few_shot_examples(examples),
    chain_of_thought(),
    generate()
]

# Use different reasoning approaches
solver=[
    system_message(SYSTEM_MESSAGE),
    self_critique(),
    generate()
]
```

### Custom Scoring

Replace `match()` with custom scorers:

```python
from inspect_ai.scorer import model_graded_fact, accuracy

scorer=model_graded_fact()  # Use model-based grading
# or
scorer=accuracy()  # Use exact accuracy scoring
```

## Integration with Inspect AI

This evaluation suite is fully compatible with all Inspect AI features:

- **Log Viewer**: View detailed results and analysis
- **Caching**: Cache model responses to avoid re-running
- **Parallel Execution**: Run evaluations in parallel for efficiency
- **Custom Models**: Works with any supported model provider
- **Sandboxing**: Run in secure environments when needed

## Comparison to Personality Evaluations

Similar to the personality evaluations in inspect_evals, this suite provides:

- **Multiple subcategories** within each main category
- **Composite scoring** that aggregates across subcategories  
- **Hierarchical evaluation structure** from individual → category → full composite
- **Flexible usage patterns** supporting both targeted and comprehensive assessment
- **Rich metadata** for detailed analysis and filtering

The structure follows the same pattern as `personality_BFI`, `personality_TRAIT`, and `personality_PRIME` but adapted for AI risk assessment domains.