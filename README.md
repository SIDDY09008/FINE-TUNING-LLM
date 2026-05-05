# Fine-Tuning DistilBERT for Question Answering

A clean, modular repository for fine-tuning a pre-trained DistilBERT model on extractive question answering using HuggingFace Transformers and PyTorch.

The model learns to identify answer spans within a given context passage — the same approach used in benchmarks like SQuAD.

## Repository Structure

```
├── config.yaml              # Training and model configuration
├── train.py                 # Training entry point
├── infer.py                 # Inference entry point
├── requirements.txt         # Python dependencies
│
├── data/
│   ├── __init__.py
│   ├── dataset.py           # Dataset loading and tokenization pipeline
│   └── sample_qa.json       # Sample QA dataset (20 examples)
│
├── models/
│   ├── __init__.py
│   └── model.py             # Model wrapper (save, load, initialize)
│
├── training/
│   ├── __init__.py
│   ├── trainer.py           # Training loop with evaluation
│   └── metrics.py           # Exact Match and F1 scoring
│
└── inference/
    ├── __init__.py
    └── predict.py           # Prediction and interactive QA
```

## How It Works

**Extractive QA** — Given a context paragraph and a question, the model predicts the start and end positions of the answer span within the context. It does not generate new text; it selects the exact substring that answers the question.

**Fine-tuning** — We start from a pre-trained DistilBERT checkpoint and adapt it for QA by training a linear layer on top that predicts start/end token positions. The pre-trained weights capture language understanding; fine-tuning teaches the model to locate answers.

## Setup

### 1. Create Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

## Training

### Quick Start

```bash
python train.py
```

This will:
- Load the sample QA dataset from `data/sample_qa.json`
- Fine-tune `distilbert-base-uncased` for 3 epochs
- Evaluate on a validation split after each epoch
- Save the best model to `outputs/checkpoints/best/`
- Save the final model to `outputs/checkpoints/final/`

### Configuration

Edit `config.yaml` to adjust:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model.name` | `distilbert-base-uncased` | HuggingFace model identifier |
| `model.max_length` | `384` | Maximum sequence length |
| `training.epochs` | `3` | Number of training epochs |
| `training.batch_size` | `8` | Batch size |
| `training.learning_rate` | `3e-5` | Learning rate |
| `training.gradient_accumulation_steps` | `2` | Gradient accumulation |
| `data.train_file` | `data/sample_qa.json` | Path to training data |
| `data.val_split` | `0.2` | Validation split ratio |

### Training Output

```
Loading dataset and tokenizer...
Loading model: distilbert-base-uncased
  Parameters: 66,364,418
  Trainable:  66,364,418

Training on: cuda
Total epochs: 3
Train batches: 2
Val batches: 1
--------------------------------------------------
Epoch 1/3: 100%|████████████| 2/2
Epoch 1/3 | Train Loss: 5.2341 | Val EM: 0.00 | Val F1: 12.50
  -> New best model saved (F1: 12.50)

Epoch 2/3: 100%|████████████| 2/2
Epoch 2/3 | Train Loss: 4.1023 | Val EM: 25.00 | Val F1: 37.80
  -> New best model saved (F1: 37.80)

Epoch 3/3: 100%|████████████| 2/2
Epoch 3/3 | Train Loss: 3.0512 | Val EM: 50.00 | Val F1: 62.40
  -> New best model saved (F1: 62.40)

Training complete. Best F1: 62.40
```

## Inference

### Interactive Mode

```bash
python infer.py
```

You'll be prompted to enter a context and question:

```
============================================================
  Interactive Question Answering
  Type 'quit' to exit
============================================================

----------------------------------------

Context: PyTorch is an open-source machine learning framework developed by Meta AI.
Question: Who developed PyTorch?

  Answer:     Meta AI
  Confidence: 0.9234
```

### Single Prediction

```bash
python infer.py \
  --context "BERT was developed by Google AI Language in 2018." \
  --question "Who developed BERT?"
```

### Custom Model Path

```bash
python infer.py --model-dir outputs/checkpoints/final
```

## Using Your Own Dataset

Create a JSON file following this format:

```json
{
  "data": [
    {
      "context": "Your passage text here.",
      "question": "Your question about the passage?",
      "answers": {
        "text": ["exact answer span"],
        "answer_start": [0]
      }
    }
  ]
}
```

- `context`: The passage containing the answer
- `question`: The question to answer
- `answers.text`: List with the exact answer string (first element is used)
- `answers.answer_start`: Character-level offset where the answer begins in the context

Update the `data.train_file` path in `config.yaml` to point to your file:

```yaml
data:
  train_file: path/to/your/dataset.json
  val_split: 0.2
```

## Metrics

The evaluation uses standard QA metrics:

- **Exact Match (EM)**: Percentage of predictions that exactly match the ground truth (after normalization)
- **F1 Score**: Token-level F1 between predicted and ground truth answers

Both metrics normalize text by lowercasing, removing articles (a, an, the), and stripping punctuation.

## Supported Models

Any HuggingFace model compatible with `AutoModelForQuestionAnswering` works. Some options:

| Model | Parameters | Notes |
|-------|-----------|-------|
| `distilbert-base-uncased` | 66M | Default, fast, good baseline |
| `bert-base-uncased` | 110M | Standard BERT |
| `roberta-base` | 125M | Often better than BERT |
| `albert-base-v2` | 12M | Very small, decent quality |

Change the model in `config.yaml`:

```yaml
model:
  name: bert-base-uncased
```

## License

MIT
