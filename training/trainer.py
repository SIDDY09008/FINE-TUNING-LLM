import time
from pathlib import Path

import torch
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm

from training.metrics import evaluate_predictions


class Trainer:
    def __init__(self, model, train_loader, val_loader, tokenizer, config):
        self.model = model.get_model()
        self.qa_model = model
        self.tokenizer = tokenizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config["training"]
        self.paths = config["paths"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.best_f1 = 0.0

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.config["learning_rate"],
            weight_decay=self.config["weight_decay"],
        )

        total_steps = (
            len(self.train_loader)
            * self.config["epochs"]
            // self.config["gradient_accumulation_steps"]
        )
        warmup_steps = int(total_steps * self.config["warmup_ratio"])

        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

    def train(self):
        print(f"\nTraining on: {self.device}")
        print(f"Total epochs: {self.config['epochs']}")
        print(f"Train batches: {len(self.train_loader)}")
        print(f"Val batches: {len(self.val_loader)}")
        print("-" * 50)

        for epoch in range(self.config["epochs"]):
            train_loss = self._train_epoch(epoch)
            val_results = self.evaluate()

            print(
                f"\nEpoch {epoch + 1}/{self.config['epochs']} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val EM: {val_results['exact_match']:.2f} | "
                f"Val F1: {val_results['f1']:.2f}"
            )

            if self.config["save_best"] and val_results["f1"] > self.best_f1:
                self.best_f1 = val_results["f1"]
                self._save_checkpoint("best")
                print(f"  -> New best model saved (F1: {self.best_f1:.2f})")

        self._save_checkpoint("final")
        print(f"\nTraining complete. Best F1: {self.best_f1:.2f}")

    def _train_epoch(self, epoch):
        self.model.train()
        total_loss = 0.0
        self.optimizer.zero_grad()

        progress = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch + 1}",
            leave=False,
        )

        for step, batch in enumerate(progress):
            batch = {k: v.to(self.device) for k, v in batch.items()}

            outputs = self.model(**batch)
            loss = outputs.loss / self.config["gradient_accumulation_steps"]
            loss.backward()

            total_loss += outputs.loss.item()

            if (step + 1) % self.config["gradient_accumulation_steps"] == 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config["max_grad_norm"],
                )
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()

            progress.set_postfix(loss=outputs.loss.item())

        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def evaluate(self):
        self.model.eval()
        predictions = []
        ground_truths = []

        for batch in self.val_loader:
            batch = {k: v.to(self.device) for k, v in batch.items()}

            outputs = self.model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            )

            start_logits = outputs.start_logits
            end_logits = outputs.end_logits

            for i in range(len(batch["input_ids"])):
                start_idx = torch.argmax(start_logits[i]).item()
                end_idx = torch.argmax(end_logits[i]).item()

                if end_idx < start_idx:
                    end_idx = start_idx

                input_ids = batch["input_ids"][i]
                pred_tokens = input_ids[start_idx : end_idx + 1]
                pred_text = self.tokenizer.decode(pred_tokens, skip_special_tokens=True)
                predictions.append(pred_text)

                true_start = batch["start_positions"][i].item()
                true_end = batch["end_positions"][i].item()
                true_tokens = input_ids[true_start : true_end + 1]
                true_text = self.tokenizer.decode(true_tokens, skip_special_tokens=True)
                ground_truths.append(true_text)

        if not predictions:
            return {"exact_match": 0.0, "f1": 0.0}

        return evaluate_predictions(predictions, ground_truths)

    def _save_checkpoint(self, name):
        checkpoint_dir = Path(self.paths["checkpoint_dir"]) / name
        self.qa_model.model = self.model
        self.qa_model.save(checkpoint_dir)
        print(f"  Checkpoint saved: {checkpoint_dir}")
