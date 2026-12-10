# MarketPulse AI

One FastAPI app that demonstrates many machine-learning techniques on a retail theme: 13 POST endpoints, each with its own web page. The code for each technique is in its own folder, so this is a showcase of breadth, not one product.

**Read the metrics column before the feature list.** Several models are weak or were measured on very small or artificial data. The numbers below are copied from the reports in the repository.

| Page | Folder | Technique | Data | Recorded result |
|---|---|---|---|---|
| `/mlmodel` | `ml_tech` | Customer churn: decision tree, random forest, SVM | 10,000-row Churn Modelling table, 80/20 split, seed 42 | Test accuracy: tree 0.793, forest 0.867, SVM 0.862 (from re-running `python test.py`). 79.6% of the customers in the table did not churn, so always answering "stays" scores about 0.80. The tree is no better than that. |
| `/arima` `/sarima` `/lstm` | `Forecaster` | Daily units sold per product: ARIMA, SARIMA, a Keras LSTM | 4 products x 730 days (2024-01-01 to 2025-12-30). The repository does not say where the data comes from. | Mean squared error on the last 20% of days, units sold squared. ARIMA 61 to 160, SARIMA 72 to 194, LSTM 33 to 51, depending on the product. |
| `/cnn` | `deep_learning` | Product photo classifier, CNN trained from scratch | 5 classes, 349 train, 75 validation, 75 test images | Test accuracy 0.213. Guessing gives 0.200. |
| `/transfer` | `deep_learning` | Same task with ResNet50V2 transfer learning, 160x160 images (the training script uses 3 epochs) | same | Test accuracy 0.307. This is the better of the two, and still weak. |
| `/bert` | `nlp_sentiment` | Review sentiment with `cardiffnlp/twitter-roberta-base-sentiment-latest` (the page says BERT; the model is RoBERTa) | 1,200 reviews generated from templates | Accuracy 0.781 on all 1,200. |
| not served | `nlp_sentiment` | TF-IDF + logistic regression, trained but not used by the app | same | Accuracy 1.0, on its 240 held-out reviews and on all 1,200. The labels are the star rating (1-2 negative, 3 neutral, 4-5 positive) and the reviews repeat about 66 opening sentences, so this shows the task is easy here, not that the model is strong. |
| `/object` | `mainproj` | Object detection with YOLO weights in `mainproj/model/best.pt` | not in the repository | No metrics recorded. |
| `/imagegen` | `mainproj` | Text to image with `segmind/tiny-sd` (diffusers) | pretrained | Not evaluated |
| `/audiogen` | `mainproj` | Text to speech with gTTS | pretrained | Not evaluated |
| `/chatbot` | `chatbot`, `rag` | Gemini agent that answers from a knowledge base (programming, AI/ML and web development notes in `rag/data`) through Chroma retrieval | 3 documents | Not evaluated |
| `/langraphchatbot` | `LANGRAPH` | Same knowledge base through a LangGraph pipeline: research, write, then a critic step | same | Not evaluated |
| `/Langagent` | `LangChain` | Gemini tool agent that can call the forecaster, the sentiment model and the detector | - | Not evaluated |

## Run it

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt     # large: TensorFlow, PyTorch, ultralytics, diffusers
cp .env.example .env                           # then fill in the keys
uvicorn app:app --reload
```

Open `http://127.0.0.1:8000/`. The app starts without any key. Each model is loaded the first time its page is used, so the pages that need a key (`/chatbot`, `/langraphchatbot`, `/Langagent`) fail with an error until `GEMINI_API_KEY` is set, and the rest work. Image generation downloads its model on first use.

`requirements.txt` is unpinned and was not installed during the 2026-12 review. The tests below do not need it.

To retrain the churn models: `python test.py`. The other folders have their own `scripts.py` or `script.py`.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The tests stub out the model libraries and check the app itself: no route defined twice, every page renders, every endpoint a page calls exists, uploads cannot be written outside `uploads/`, each forecast route calls its own method, and the app starts without keys or model libraries. They do not test the models.

## Known limits

- The image classifiers are close to chance. Do not present them as working models; either train longer on more images or label the pages as demonstrations.
- The sentiment data is generated from templates, so its numbers say little about real reviews.
- Models and images take about 400 MB of the repository, and `deep_learning/artifacts/tl_model.keras` is 99.9 MB, just under GitHub's 100 MB file limit. Git history still holds files that were later removed (uploaded images, generated audio and pictures), so a fresh clone is still large. Moving the models to the Hugging Face Hub or Git LFS and rewriting history would fix that.
- The saved churn models are `joblib` pickles. Load only files you made yourself.
- Uploaded images are kept in `uploads/` and never deleted.

## Layout

```text
app.py              FastAPI app and routes
uploads.py          safe saving of uploaded images
templates/, static/ web pages and styles
ml_tech/            churn models
Forecaster/         ARIMA, SARIMA, LSTM
deep_learning/      CNN and transfer learning, dataset, metrics_report.json
nlp_sentiment/      sentiment models and comparison
mainproj/           detection, image and audio generation
rag/                document loading, chunking, Chroma, Gemini answer
chatbot/ LANGRAPH/ LangChain/   the three Gemini front ends
tests/
```
