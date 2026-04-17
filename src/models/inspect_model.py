from pathlib import Path
import pickle
import numpy as np

MODEL_PATH = Path("artifacts/sentiment_model.pkl")
VECTORIZER_PATH = Path("artifacts/tfidf_vectorizer.pkl")


def main() -> None:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)

    feature_names = np.array(vectorizer.get_feature_names_out())
    classes = model.classes_

    print("Классы:", classes)
    print()

    for i, cls in enumerate(classes):
        coefs = model.coef_[i]
        top_pos_idx = np.argsort(coefs)[-15:][::-1]
        top_neg_idx = np.argsort(coefs)[:15]

        print(f"=== Самые сильные признаки для класса {cls} ===")
        print("Плюс:")
        for idx in top_pos_idx:
            print(f"  {feature_names[idx]} -> {coefs[idx]:.4f}")

        print("Минус:")
        for idx in top_neg_idx:
            print(f"  {feature_names[idx]} -> {coefs[idx]:.4f}")
        print()


if __name__ == "__main__":
    main()