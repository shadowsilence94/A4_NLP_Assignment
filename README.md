---
title: NLI Text Similarity App
emoji: 🧠
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 8000
---

# NLI Text Similarity App (A4 Assignment)

**Name:** HTUT KO KO
**ID:** st126010

I implemented a Mini-BERT model from scratch and fine-tuned it as a Sentence-BERT (S-BERT) model for Natural Language Inference (NLI) tasks. This project includes a modern web application for real-time similarity analysis.

## Project Structure

- `A4_BERT.ipynb`: Task 1 - I pre-trained BERT from scratch on WikiText-103.
- `A4_Climate_FEVER.ipynb`: Task 2 - I fine-tuned S-BERT on the Climate-FEVER dataset.
- `A4_Option_SNLI.ipynb`: Alternative training notebook where I trained on the SNLI dataset.
- `A4_Option_MNLI.ipynb`: Focused notebook where I trained on the MNLI dataset.
- `app/`: My Flask web application components.
- `models/`: Squared model weights (`bert_trained.pt`, `sbert_climate_fever.pt`, `sbert_snli.pt`, `sbert_mnli.pt`).

## Final Results

I trained the models on three different datasets. Here are the results I achieved:

| Dataset | Epochs | Accuracy | Loss |
| :--- | :--- | :--- | :--- |
| **Climate-FEVER** | 200 | **50.5%** | 0.0000 |
| **SNLI** | 200 | **50.8%** | ~0.59 |
| **MNLI** | 100 | **41.5%** | 0.0000 |

### detailed Climate-FEVER Metrics

| Class | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :--- |
| Entailment | 0.33 | 0.28 | 0.30 |
| Neutral | 0.62 | 0.68 | 0.65 |
| Contradiction | 0.40 | 0.55 | 0.46 |

## Limitations & Analysis

### 1. Vocabulary Size
I limited the vocabulary size to **5004** (compared to standard BERT's 30,522) to ensure the model could be trained precisely on the smaller WikiText-103 subset. While this improved convergence for this assignment, it restricts the model's ability to understand rare words outside this vocabulary.

### 2. Tokenizer Mismatch
A challenge I encountered was using the standard `BertTokenizer` with my custom Mini-BERT. The tokenizer produces IDs > 5004, which caused `IndexError` in the web app. I resolved this by implementing a clamping mechanism in `app.py` to map unknown tokens to the `[UNK]` ID.

### 3. Model Depth
I used a "Mini-BERT" configuration (`n_layers=2`, `d_model=256`) instead of the base (`n_layers=12`, `d_model=768`). This trade-off significantly reduced training time but naturally limits the model's capacity to capture complex linguistic nuances compared to the full BERT-Base.

## Demonstration

![WebUI](demo.gif)

## How to Run

### 1. Setup Environment

```bash
pip install -r requirements.txt
```

### 2. Run the Web App

```bash
python app/app.py
```

Access the app at `http://127.0.0.1:8000`.

## Features

- **Modern UI**: I designed a Glassmorphism theme with a dynamic background.
- **Multi-Model Support**: Users can select between Climate-FEVER, SNLI, or MNLI trained models.
- **Explainable AI**: The app displays the probability distribution for each prediction.

## References

1.  **BERT / WikiText-103**: Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2016). *Pointer Sentinel Mixture Models*.
2.  **S-BERT (Sentence-BERT)**: Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*.
3.  **Climate-FEVER**: Diggelmann, T., Boyd-Graber, J., Bulian, J., Ciaramita, M., & Leippold, M. (2020). *CLIMATE-FEVER: A Dataset for Verification of Real-World Climate Claims*.
4.  **SNLI**: Bowman, S. R., Angeli, G., Potts, C., & Manning, C. D. (2015). *A large annotated corpus for learning natural language inference*.
5.  **MNLI**: Williams, A., Nangia, N., & Bowman, S. R. (2018). *A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference*.
