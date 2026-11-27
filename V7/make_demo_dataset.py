"""Creates data/demo_labelled_240.csv: SYNTHETIC reviews assembled from phrase pools, labelled by VADER.
Labels are MACHINE-GENERATED (not human-verified). Because the text is template-made, model scores on
this file will look better than they would on real reviews. It exists only to demo the pipeline."""
import random

import pandas as pd

import vader_backend
from kpis import load_feedback

random.seed(7)
products = ["Laptop", "Mobile", "Headphones", "Smart Watch", "Tablet"]
aspects = ["battery life", "screen", "sound quality", "delivery", "customer support", "build quality",
           "price", "app", "camera", "keyboard"]
pos = ["Excellent {a}, I am very happy.", "Great {a} and works perfectly.", "I love the {a}, highly recommended.",
       "Amazing {a}, better than expected.", "The {a} is fantastic and reliable."]
neg = ["Terrible {a}, very disappointed.", "The {a} is awful and stopped working.", "Poor {a}, I regret buying this.",
       "Horrible {a}, a complete waste of money.", "The {a} is bad and frustrating."]
neu = ["The {a} is okay.", "The {a} arrived on Tuesday.", "I used the {a} for a week.",
       "The {a} is described in the manual.", "I ordered it with the standard {a}."]
rows = []
for i in range(1, 241):
    pool = random.choices([pos, neg, neu], weights=[4, 4, 3])[0]
    rows.append({"customer_id": f"D{i:03d}", "product": random.choice(products),
                 "feedback": random.choice(pool).format(a=random.choice(aspects))})
pd.DataFrame(rows).to_csv("data/_tmp_demo.csv", index=False)
res = vader_backend.analyze(load_feedback("data/_tmp_demo.csv"))
out = res[["customer_id", "product", "feedback", "sentiment"]].copy()
out["label_source"] = "machine_generated_vader_synthetic_text"
out = out[out["sentiment"].isin(["positive", "neutral", "negative"])]
out.to_csv("data/demo_labelled_240.csv", index=False)
import os; os.remove("data/_tmp_demo.csv")
print(out["sentiment"].value_counts().to_dict(), "rows:", len(out))
