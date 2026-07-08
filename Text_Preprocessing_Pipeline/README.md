# Text Preprocessing Pipeline with Custom Tokenization & Lemmatization

A modular, reusable text preprocessing pipeline that cleans raw text and
prepares it for downstream NLP / ML tasks.

## Project Structure
```
Text_Preprocessing_Pipeline/
│── main.py             # CLI entry point (menu-driven)
│── preprocessing.py    # Core pipeline: cleaning, tokenizing, stopwords, lemmatization, stemming
│── dataset.csv          # Sample sentences for batch-processing demo
│── processed_output.csv # Generated after running batch processing
│── README.md
```

## Requirements
```
pip install nltk
```
The first run automatically downloads the small NLTK data packages
(`stopwords`, `wordnet`, `omw-1.4`) needed for stopword removal and
lemmatization.

## Pipeline Steps
1. **Text Cleaning** (`clean_text`) — lowercase, remove punctuation, special
   characters, and numbers, collapse extra whitespace.
2. **Custom Tokenization** (`custom_tokenize`) — a hand-written regex
   tokenizer (`re.findall(r'\b\w+\b', text)`), not a library's default
   tokenizer.
3. **Stopword Removal** (`remove_stopwords`) — combines NLTK's English
   stopword list with a small custom fallback list.
4. **Lemmatization** (`lemmatize_tokens`) — NLTK's `WordNetLemmatizer`
   (verb pass + noun pass, so both "running → run" and "tools → tool" work).
5. **Stemming** (bonus, `stem_tokens`) — `PorterStemmer`, shown side-by-side
   with lemmatization for comparison.

All steps are combined into one reusable function, `preprocess()`, and also
wrapped in a `TextPreprocessor` class for object-oriented use in larger
projects.

## Example
**Input:**
```
I am loving the new AI tools! They are running amazingly well.
```
**Output:**
```
['love', 'new', 'ai', 'tool', 'run', 'amazingly', 'well']
```
This matches the pipeline's target output exactly.

## Running the Project
```
python main.py
```
```
===== TEXT PREPROCESSING PIPELINE =====
1: Single text
2: Batch processing
3: Exit
Enter your choice (1-3):
```
- **Option 1** — type any sentence; the tool logs every pipeline stage
  (cleaning → tokenizing → stopword removal → lemmatization) and also
  shows the stemmed version for comparison.
- **Option 2** — reads all rows from `dataset.csv`, processes each one,
  prints raw vs. processed side by side, and saves everything to
  `processed_output.csv`.

## Edge Cases Handled
- Empty input strings
- Punctuation-heavy / special-character text (e.g. `"Wow!!! 100% worth it :)"`)
- Mixed-case and mixed alphanumeric text
- Contractions (e.g. "I've", "doesn't") are cleaned safely without crashing

## Bonus Features Implemented
- ✅ Raw vs. processed text comparison (printed for every input)
- ✅ Stemming (PorterStemmer) shown alongside lemmatization
- ✅ Full dataset batch processing exported to `processed_output.csv`
- ✅ Step-by-step logging (`verbose=True` prints every stage)
- ✅ CLI menu with Single text / Batch processing options
