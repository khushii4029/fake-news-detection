# Fake News Detector

A machine learning CLI tool that classifies news text as **REAL NEWS** or **FAKE NEWS** using TF-IDF vectorization and Logistic Regression (`scikit-learn`).

## Project Structure

- `fake_news_detector.py` — Loads the dataset, trains the TF-IDF + Logistic Regression model, reports test accuracy, and runs an interactive prediction prompt.
- `news.csv` — Labeled dataset with `text` and `label` (`1` = Fake, `0` = Real) columns.
- `requirements.txt` — Python dependencies (`pandas`, `scikit-learn`).

## Setup & Usage

1. Activate the virtual environment (or use `venv/bin/python`):
   ```bash
   source venv/bin/activate
   ```
   If setting up a fresh environment, install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the detector:
   ```bash
   python fake_news_detector.py
   ```
   Or directly with the project's virtual environment:
   ```bash
   venv/bin/python fake_news_detector.py
   ```

3. Enter any news headline or article snippet when prompted, or type `exit` to quit.

## Custom Dataset

You can replace `news.csv` with a larger dataset (such as the Kaggle Fake News dataset) as long as it contains `text` and `label` columns (`1` / `FAKE` for fake news, `0` / `REAL` for real news).
