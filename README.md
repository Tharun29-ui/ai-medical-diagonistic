# medical_diagnosis_assistant

A complete classical-AI medical diagnosis assistant built with Flask. The app combines 9 AI modules: graph search, heuristic search, forward/backward chaining, state-space planning, partial-order planning, Bayesian inference, HMM stage decoding, and NLP expert rules.

## 1) Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 2) NLTK data downloads (one-time)

Run this once in Python:

```python
import nltk
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("averaged_perceptron_tagger")
nltk.download("wordnet")
```

## 3) Run Flask app

```bash
python app.py
```

Open: `http://127.0.0.1:5000/`

## 4) Run each module standalone

```bash
python ai_engine/search/run_search.py
python ai_engine/heuristic/run_astar.py
python ai_engine/chaining/run_chaining.py
python ai_engine/planning/run_planning.py
python ai_engine/probabilistic/run_probabilistic.py
python ai_engine/probabilistic/hmm.py
python ai_engine/nlp/run_nlp.py
```

## 5) Run tests

```bash
pytest -q
```

## 6) API usage

### POST /api/diagnose

```bash
curl -X POST http://127.0.0.1:5000/api/diagnose \
  -H "Content-Type: application/json" \
  -d "{\"name\":\"Arun\",\"age\":42,\"gender\":\"male\",\"free_text\":\"I have high fever, cough and severe body pain\",\"selected_symptoms\":[\"fever\",\"cough\",\"fatigue\",\"headache\"]}"
```

### GET /api/diseases

```bash
curl http://127.0.0.1:5000/api/diseases
```

### GET /api/symptoms

```bash
curl http://127.0.0.1:5000/api/symptoms
```

## 7) Data source note

The project structure follows the Kaggle Disease Symptom Description Dataset format:
- `data/diseases.json`
- `data/sample/patients.csv`
- `ai_engine/chaining/rules.json`
- `ai_engine/probabilistic/cpt_data.json`
- `ai_engine/nlp/symptom_synonyms.json`

All modules run fully offline once files are present.
