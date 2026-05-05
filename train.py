import yaml

from data import create_dataloaders
from models import QAModel
from training import Trainer


def main():
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    print("Loading dataset and tokenizer...")
    train_loader, val_loader, tokenizer = create_dataloaders(config)

    print(f"Loading model: {config['model']['name']}")
    qa_model = QAModel(config["model"]["name"])
    print(f"  Parameters: {qa_model.num_parameters():,}")
    print(f"  Trainable:  {qa_model.num_trainable_parameters():,}")

    trainer = Trainer(qa_model, train_loader, val_loader, tokenizer, config)
    trainer.train()


if __name__ == "__main__":
    main()
