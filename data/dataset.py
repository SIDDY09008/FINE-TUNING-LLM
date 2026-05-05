import json
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import AutoTokenizer


class QADataset(Dataset):
    def __init__(self, encodings):
        self.encodings = encodings

    def __len__(self):
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx):
        return {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}


def load_qa_data(filepath):
    filepath = Path(filepath)
    with open(filepath, "r", encoding="utf-8") as f:
        raw = json.load(f)

    contexts = []
    questions = []
    answers = []

    for item in raw["data"]:
        contexts.append(item["context"])
        questions.append(item["question"])
        answers.append(item["answers"])

    return contexts, questions, answers


def find_answer_positions(tokenizer, encodings, answers, contexts):
    start_positions = []
    end_positions = []

    for i in range(len(answers)):
        answer_text = answers[i]["text"][0]
        answer_start_char = answers[i]["answer_start"][0]
        answer_end_char = answer_start_char + len(answer_text)

        start_token = encodings.char_to_token(i, answer_start_char, sequence_index=1)
        end_token = encodings.char_to_token(i, answer_end_char - 1, sequence_index=1)

        if start_token is None or end_token is None:
            start_positions.append(0)
            end_positions.append(0)
        else:
            start_positions.append(start_token)
            end_positions.append(end_token)

    return start_positions, end_positions


def prepare_features(contexts, questions, answers, tokenizer, max_length=384, stride=128):
    encodings = tokenizer(
        questions,
        contexts,
        max_length=max_length,
        truncation="only_second",
        stride=stride,
        return_overflowing_tokens=False,
        return_offsets_mapping=False,
        padding="max_length",
    )

    start_positions, end_positions = find_answer_positions(
        tokenizer, encodings, answers, contexts
    )

    encodings["start_positions"] = start_positions
    encodings["end_positions"] = end_positions

    return encodings


def create_dataloaders(config):
    tokenizer = AutoTokenizer.from_pretrained(config["model"]["name"])

    contexts, questions, answers = load_qa_data(config["data"]["train_file"])

    encodings = prepare_features(
        contexts,
        questions,
        answers,
        tokenizer,
        max_length=config["model"]["max_length"],
        stride=config["model"]["stride"],
    )

    full_dataset = QADataset(encodings)

    val_split = config["data"]["val_split"]
    val_size = int(len(full_dataset) * val_split)
    train_size = len(full_dataset) - val_size

    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
    )

    return train_loader, val_loader, tokenizer
