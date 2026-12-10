from functools import lru_cache

from transformers import pipeline

MODEL_ID = "cardiffnlp/twitter-roberta-base-sentiment-latest"

@lru_cache(maxsize=1)
def get_classifier():
    # Build the model once. It used to be rebuilt on every request.
    return pipeline("sentiment-analysis", model=MODEL_ID, tokenizer=MODEL_ID)


def predict(text):
    result = get_classifier()(text)
    return result[0]["label"].title()


def main():
    question = input("\nType a review\n")
    answer = predict(question)
    print(f"The review's sentiment is :{answer}")

if __name__ == "__main__":
    main()