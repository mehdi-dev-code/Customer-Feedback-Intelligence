# V6 - V5 + Predictive Intelligence (buttons, not an LLM agent)
Binary (negative vs non-negative) and three-class models: TF-IDF + Logistic Regression / Random Forest, stratified CV.
Rules: **profile first** (training is refused otherwise), at least 10 reviews per class (otherwise deferred), metrics include
per-class negative precision/recall/F1, majority-class baseline, ROC-AUC (binary) and cautions; results are saved to
`models/metrics.json` and survive a restart. Labels come from VADER/Azure = machine-generated, not human-verified.
Try training on `data/demo_240_reviews.csv` (synthetic template text: its near-perfect scores are NOT real-world accuracy).
Note: V6 is a UI with fixed rules, not an LLM-orchestrated agent; V7 has the tool-calling predictive agent.
