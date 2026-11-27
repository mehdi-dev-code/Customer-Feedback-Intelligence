"""V4: PowerPoint executive report built from the calculated KPIs and the report sections."""
import io

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE
from pptx.util import Inches, Pt


def _text_slide(prs, title, lines, size=18):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    s.shapes.title.text = title
    box = s.shapes.add_textbox(Inches(0.6), Inches(1.5), Inches(8.8), Inches(5))
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = "• " + line
        p.font.size = Pt(size)
    return s


def build_pptx(k, report):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(10), Inches(7.5)

    s = prs.slides.add_slide(prs.slide_layouts[0])
    s.shapes.title.text = "Customer Feedback Executive Report"
    s.placeholders[1].text = f"Sentiment backend: {k['backend']}\n{report['label']}"

    _text_slide(prs, "Key KPIs", [
        f"Reviews analysed: {k['total_reviews']}",
        f"Positive {k['sentiment_pct']['positive']}% | Neutral {k['sentiment_pct']['neutral']}% | "
        f"Negative {k['sentiment_pct']['negative']}%",
        f"Net sentiment score: {k['net_sentiment_score']}",
        f"Highest-risk product: {k['highest_risk_product']}",
    ], 20)

    s = prs.slides.add_slide(prs.slide_layouts[5])
    s.shapes.title.text = "Sentiment by product"
    cd = CategoryChartData()
    cd.categories = [p["product"] for p in k["by_product"]]
    for name in ("positive", "neutral", "negative"):
        cd.add_series(name.title(), [p[name] for p in k["by_product"]])
    s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.7), Inches(1.5),
                       Inches(8.6), Inches(5), cd).chart.has_legend = True

    if k["complaint_categories"]:
        _text_slide(prs, "Top complaint categories",
                    [f"{c['category']}: {c['count']}" for c in k["complaint_categories"][:6]], 20)

    for sec in report["sections"]:
        _text_slide(prs, sec["title"], sec["items"], 16)

    buf = io.BytesIO()
    prs.save(buf)
    buf.seek(0)
    return buf
