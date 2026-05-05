import torch
from models.model import QAModel


class QAPredictor:
    def __init__(self, model_dir):
        self.qa_model = QAModel.load(model_dir)
        self.model = self.qa_model.get_model()
        self.tokenizer = self.qa_model.get_tokenizer()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict(self, context, question, max_length=384):
        inputs = self.tokenizer(
            question,
            context,
            max_length=max_length,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        outputs = self.model(**inputs)

        start_logits = outputs.start_logits[0]
        end_logits = outputs.end_logits[0]

        start_probs = torch.softmax(start_logits, dim=-1)
        end_probs = torch.softmax(end_logits, dim=-1)

        start_idx = torch.argmax(start_logits).item()
        end_idx = torch.argmax(end_logits).item()

        if end_idx < start_idx:
            end_idx = start_idx

        input_ids = inputs["input_ids"][0]
        answer_tokens = input_ids[start_idx : end_idx + 1]
        answer = self.tokenizer.decode(answer_tokens, skip_special_tokens=True)

        confidence = (start_probs[start_idx] * end_probs[end_idx]).item()

        return {
            "answer": answer,
            "confidence": round(confidence, 4),
            "start": start_idx,
            "end": end_idx,
        }

    def interactive(self):
        print("\n" + "=" * 60)
        print("  Interactive Question Answering")
        print("  Type 'quit' to exit")
        print("=" * 60)

        while True:
            print("\n" + "-" * 40)
            context = input("\nContext: ").strip()
            if context.lower() == "quit":
                break

            question = input("Question: ").strip()
            if question.lower() == "quit":
                break

            result = self.predict(context, question)

            print(f"\n  Answer:     {result['answer']}")
            print(f"  Confidence: {result['confidence']:.4f}")
