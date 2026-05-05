from pathlib import Path

from transformers import AutoModelForQuestionAnswering, AutoTokenizer


class QAModel:
    def __init__(self, model_name="distilbert-base-uncased"):
        self.model_name = model_name
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    def get_model(self):
        return self.model

    def get_tokenizer(self):
        return self.tokenizer

    def save(self, output_dir):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)

    @classmethod
    def load(cls, model_dir):
        instance = cls.__new__(cls)
        instance.model_name = model_dir
        instance.model = AutoModelForQuestionAnswering.from_pretrained(model_dir)
        instance.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        return instance

    def num_parameters(self):
        return sum(p.numel() for p in self.model.parameters())

    def num_trainable_parameters(self):
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
