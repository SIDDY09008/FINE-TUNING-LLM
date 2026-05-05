import argparse

from inference import QAPredictor


def main():
    parser = argparse.ArgumentParser(description="Question Answering Inference")
    parser.add_argument(
        "--model-dir",
        type=str,
        default="outputs/checkpoints/best",
        help="Path to the trained model directory",
    )
    parser.add_argument(
        "--context",
        type=str,
        default=None,
        help="Context passage (omit for interactive mode)",
    )
    parser.add_argument(
        "--question",
        type=str,
        default=None,
        help="Question to ask (omit for interactive mode)",
    )
    args = parser.parse_args()

    predictor = QAPredictor(args.model_dir)

    if args.context and args.question:
        result = predictor.predict(args.context, args.question)
        print(f"\nAnswer:     {result['answer']}")
        print(f"Confidence: {result['confidence']:.4f}")
    else:
        predictor.interactive()


if __name__ == "__main__":
    main()
