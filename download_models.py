from transformers import AutoTokenizer, AutoModelForTokenClassification

MODEL_NAME = "Davlan/distilbert-base-multilingual-cased-ner-hrl"


def main():
    AutoTokenizer.from_pretrained(MODEL_NAME)
    AutoModelForTokenClassification.from_pretrained(MODEL_NAME)
    print(f"Downloaded tokenizer and model: {MODEL_NAME}")


if __name__ == "__main__":
    main()
