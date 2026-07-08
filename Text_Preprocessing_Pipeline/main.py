"""
main.py
-------
CLI entry point for the Text Preprocessing Pipeline.

Menu:
    1: Single text
    2: Batch processing (from dataset.csv, results exported to processed_output.csv)
    3: Exit

Run:
    python main.py
"""

import os
import csv

from preprocessing import preprocess, clean_text, stem_tokens, custom_tokenize, remove_stopwords

DATASET_PATH = os.path.join(os.path.dirname(__file__), "dataset.csv")
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "processed_output.csv")


def handle_single_text():
    text = input("Enter your sentence: ")
    if not text or not text.strip():
        print("Empty input received. Please enter some text.")
        return

    print("\n--- Raw text ---")
    print(text)

    tokens_lemma = preprocess(text, verbose=True, use_stemming=False)
    print("\n--- Processed (Lemmatized) ---")
    print(tokens_lemma)

    # Bonus: compare with stemming
    cleaned = clean_text(text)
    raw_tokens = remove_stopwords(custom_tokenize(cleaned))
    tokens_stem = stem_tokens(raw_tokens)
    print("\n--- Processed (Stemmed, for comparison) ---")
    print(tokens_stem)


def handle_batch_processing():
    if not os.path.exists(DATASET_PATH):
        print(f"No dataset found at {DATASET_PATH}.")
        print("You can create one with a single 'text' column, "
              "or choose option 1 for a single sentence instead.")
        return

    rows = []
    with open(DATASET_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row.get("text", ""))

    print(f"Loaded {len(rows)} rows from dataset.csv. Processing...\n")

    results = []
    for i, text in enumerate(rows, start=1):
        processed = preprocess(text, verbose=False, use_stemming=False)
        results.append((text, " ".join(processed)))
        print(f"{i}. '{text}' -> {processed}")

    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["raw_text", "processed_text"])
        writer.writerows(results)

    print(f"\nProcessed dataset saved to: {OUTPUT_PATH}")


def main():
    while True:
        print("\n===== TEXT PREPROCESSING PIPELINE =====")
        print("1: Single text")
        print("2: Batch processing")
        print("3: Exit")
        choice = input("Enter your choice (1-3): ").strip()

        if choice == "1":
            handle_single_text()
        elif choice == "2":
            handle_batch_processing()
        elif choice == "3":
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please enter 1, 2, or 3.")


if __name__ == "__main__":
    main()
