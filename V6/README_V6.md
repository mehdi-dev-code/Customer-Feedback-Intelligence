# V6 Predictive Intelligence Agent

V6 adds local supervised ML to the V5 app. It profiles the analysed dataset, trains binary and three-class TF-IDF classifiers, reports stratified cross-validation metrics, and predicts new text with probabilities.

## Run
1. Create/activate a Python 3.11 virtual environment.
2. `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and configure your existing OpenAI settings (needed for V4/V5).
4. `python app.py` and open http://127.0.0.1:8000.
5. Analyse CSV, profile the dataset, train one task at a time, then test a new review.

## Important interpretation
The V3/V5 VADER sentiment values are weak labels if not human-annotated. Metrics therefore measure agreement with those supplied labels, not independently verified sentiment accuracy. The application requires at least two examples per class before stratified CV. Small datasets produce unstable estimates. Models are saved under `models/`.
