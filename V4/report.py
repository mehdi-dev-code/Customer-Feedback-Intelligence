"""Template-based executive report. Backend-independent: V1, V2 and V3 share it.
No generative model is used, and the report says so."""

REPORT_LABEL = "Template-based report (no generative AI model was used)"

ACTIONS = {
    "Delivery": "Review courier performance and packaging for late or damaged orders.",
    "Battery": "Check battery and charging complaints with the product team and the supplier.",
    "Product quality": "Inspect recent returns and defects, and review supplier quality checks.",
    "Customer support": "Review support response times and the refund process.",
    "Price / value": "Compare price against competitors and clarify what the product includes.",
    "Software / app": "Prioritise fixes for app crashes and bugs in the next release.",
    "Connectivity": "Test pairing and connection stability on common phones and devices.",
    "Other / uncategorised": "Read a sample of the uncategorised reviews to find new themes.",
}


def _backend_limitation(backend):
    b = backend.lower()
    if "azure" in b:
        return ("Sentiment labels come from Azure AI Language, a trained model that gives "
                "estimates, not ground truth. Short, neutral or mixed reviews can be pushed "
                "to positive or negative.")
    if "vader" in b:
        return ("VADER is a word-list (lexicon) method built for short English social-media "
                "text. It can miss sarcasm, negation, product-specific wording and mixed "
                "opinions.")
    if "distilbert" in b:
        return ("DistilBERT SST-2 is an English binary model (positive or negative only). "
                "It has no neutral class, so neutral or mixed reviews are forced into one "
                "of two labels.")
    return "Sentiment labels are model estimates, not ground truth."


def build_template_report(k):
    pct = k["sentiment_pct"]
    sections = []

    overview = (
        f"This report covers {k['total_reviews']} customer reviews analysed with "
        f"{k['backend']}. {pct['positive']}% were positive, {pct['negative']}% negative, "
        f"{pct['neutral']}% neutral and {pct['mixed']}% mixed. The net sentiment score is "
        f"{k['net_sentiment_score']} (positive % minus negative %)."
    )
    if k["failed_rows"]:
        overview += f" {k['failed_rows']} rows could not be analysed and are excluded."
    sections.append({"title": "Overview", "items": [overview]})

    products = [p for p in k["by_product"] if p["reviews"] >= 2]
    findings = []
    if products:
        worst = products[0]
        best = max(products, key=lambda p: (p["net_sentiment"], p["reviews"]))
        findings.append(
            f"Highest risk product: {worst['product']} with {worst['negative_rate']}% "
            f"negative reviews out of {worst['reviews']}.")
        findings.append(
            f"Best performing product: {best['product']} with a net sentiment of "
            f"{best['net_sentiment']} out of {best['reviews']} reviews.")
    else:
        findings.append("No product has at least 2 reviews, so products cannot be compared yet.")
    sections.append({"title": "Product findings", "items": findings})

    cats = k["complaint_categories"][:3]
    if cats:
        top = [f"{c['category']} ({c['count']} {'mention' if c['count'] == 1 else 'mentions'})" for c in cats]
        sections.append({"title": "Top complaint areas", "items": ["; ".join(top) + "."]})
        sections.append({"title": "Suggested actions",
                         "items": [ACTIONS.get(c["category"], ACTIONS["Other / uncategorised"])
                                   for c in cats]})
    else:
        sections.append({"title": "Top complaint areas",
                         "items": ["No negative or mixed reviews were found."]})

    limits = [
        _backend_limitation(k["backend"]),
        "Complaint categories are rule-based keyword matches. A review can match several "
        "categories, wording outside the keyword list is missed, and some matches are wrong "
        "(for example, a complaint about a charging case can be counted under Battery).",
        "Analysis assumes English text.",
    ]
    if k["total_reviews"] < 30:
        limits.append("The sample is small, so percentages and rankings can change a lot "
                      "with a few reviews.")
    sections.append({"title": "Limitations", "items": limits})

    return {"label": REPORT_LABEL, "sections": sections}
