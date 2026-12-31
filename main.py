import argparse

from src.prediction.predict import predict_external_image, predict_image


def main() -> None:
    parser = argparse.ArgumentParser(description="Traditional ML facial expression recognition")
    parser.add_argument("image", help="Path to a grayscale or colour facial image")
    parser.add_argument("--model", default="models/jaffe_fusion_svm.joblib")
    parser.add_argument("--full-image", action="store_true", help="Detect and crop the largest face")
    args = parser.parse_args()
    try:
        predicted = predict_external_image(args.model, args.image) if args.full_image else predict_image(args.model, args.image)
        print(f"Predicted emotion: {predicted}")
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
