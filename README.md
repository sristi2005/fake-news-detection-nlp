📰 Fake News Detection using NLP

Overview

Fake news has become a major challenge in the digital era, spreading misinformation rapidly through social media and online platforms.
This project implements a machine learning–based Fake News Detection system using Natural Language Processing (NLP) techniques to classify news articles as FAKE or REAL based on textual content.

The system uses TF-IDF vectorization for feature extraction and a Passive Aggressive Classifier, which is efficient and well-suited for large-scale text classification tasks.

Objectives
* Detect and classify fake news articles automatically
* Apply NLP techniques for text preprocessing
* Train a machine learning model for reliable prediction
* Evaluate model performance using standard metrics
* Provide a simple interface for real-time prediction

🧠 Methodology
1. Data Collection
   * Fake and Real news datasets obtained from Kaggle

2. Data Preprocessing
   * Lowercasing
   * Stopword removal
   * Punctuation and noise removal
   * Tokenization and text cleaning

3. Feature Extraction
   * TF-IDF (Term Frequency–Inverse Document Frequency)

4. Model Training
   * Passive Aggressive Classifier
   * Train–test split (80% training, 20% testing)

5. Evaluation
   * Accuracy
   * Precision
   * Recall
   * F1-Score
   * Confusion Matrix
     
⚙️ Technologies Used

* **Programming Language:** Python
* **Libraries:**
  * Scikit-learn
  * NLTK
  * Pandas
  * NumPy
  * Matplotlib
* **ML Algorithm:** Passive Aggressive Classifier
* **Vectorization:** TF-IDF

📊 Results
* Achieved **high accuracy (~99%)** on test data
* Balanced precision and recall for both FAKE and REAL classes
* Minimal false positives and false negatives

📁 Dataset
Due to GitHub file size limitations, the full dataset is **not included** in this repository.

* A small `sample_data.csv` is provided to demonstrate the dataset structure.
* Full dataset source:
  👉 [https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)

▶️ How to Run

```bash
pip install -r requirements.txt
python app.py
```





