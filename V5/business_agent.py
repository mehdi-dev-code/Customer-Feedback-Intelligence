"""OpenAI function-calling orchestration for the Business Analyst agent."""
import json, os, time
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
import agent_tools

load_dotenv(Path(__file__).resolve().parent / '.env')

TOOL_DEFS = [
 {"type":"function","function":{"name":"get_business_kpis","description":"Get calculated overall business KPIs and sentiment breakdown.","parameters":{"type":"object","properties":{},"additionalProperties":False}}},
 {"type":"function","function":{"name":"get_product_performance","description":"Get product-wise review counts, negative rates and net sentiment. Optionally filter by product name.","parameters":{"type":"object","properties":{"product":{"type":"string"}},"additionalProperties":False}}},
 {"type":"function","function":{"name":"get_complaint_analysis","description":"Get complaint category counts and their limitations.","parameters":{"type":"object","properties":{},"additionalProperties":False}}},
 {"type":"function","function":{"name":"search_customer_feedback","description":"Search actual customer review text by keywords and optional product.","parameters":{"type":"object","properties":{"query":{"type":"string"},"product":{"type":"string"},"limit":{"type":"integer"}},"required":["query"],"additionalProperties":False}}},
 {"type":"function","function":{"name":"calculate_average","description":"Calculate average negative rate, net sentiment or review count across products.","parameters":{"type":"object","properties":{"field":{"type":"string","enum":["negative_rate","net_sentiment","reviews"]}},"required":["field"],"additionalProperties":False}}}
]


def ask_business_agent(question, history, kpis, rows):
    key = os.getenv('OPENAI_API_KEY','').strip()
    if not key or 'your-' in key.lower():
        raise RuntimeError('OPENAI_API_KEY is missing in .env')
    client = OpenAI(api_key=key, timeout=45, max_retries=1)
    model = os.getenv('OPENAI_MODEL','gpt-4o-mini')
    messages = [{"role":"system","content":("You are a careful Customer Feedback Business Analyst. You MUST call Python tools for dataset facts; do not invent numbers. "
      "Use multiple tools when needed. Cite review evidence by quoting short excerpts and naming product/sentiment. "
      "Explain that sentiment labels and complaint categories may be imperfect. Distinguish observed evidence from hypotheses. "
      "If tools return no evidence, say so. Keep recommendations actionable.") }]
    for m in history[-6:]:
        if m.get('role') in ('user','assistant') and isinstance(m.get('content'),str):
            messages.append({"role":m['role'],"content":m['content'][:1500]})
    messages.append({"role":"user","content":question[:2000]})
    traces=[]
    for rnd in range(1, 6):
        response=client.chat.completions.create(model=model,messages=messages,tools=TOOL_DEFS,tool_choice='auto',temperature=0.1,max_tokens=900)
        msg=response.choices[0].message
        if not msg.tool_calls:
            return (msg.content or 'No answer returned.'), model, traces
        messages.append({"role":"assistant","content":msg.content,"tool_calls":[tc.model_dump() for tc in msg.tool_calls]})
        for tc in msg.tool_calls:
            started=time.perf_counter(); name=tc.function.name; args={}
            try:
                args=json.loads(tc.function.arguments or '{}')
                if name=='get_business_kpis': result=agent_tools.get_business_kpis(kpis)
                elif name=='get_product_performance': result=agent_tools.get_product_performance(kpis, args.get('product',''))
                elif name=='get_complaint_analysis': result=agent_tools.get_complaint_analysis(kpis)
                elif name=='search_customer_feedback': result=agent_tools.search_customer_feedback(rows, **args)
                elif name=='calculate_average': result=agent_tools.calculate_average(kpis.get('by_product',[]), **args)
                else: result={"error":"Unknown tool"}
                status='success'
            except Exception as exc:
                result={"error":str(exc)}; status='error'
            duration=round((time.perf_counter()-started)*1000,1)
            traces.append({"round":rnd,"tool":name,"args":json.dumps(args if isinstance(args,dict) else {},default=str)[:120],"status":status,"duration_ms":duration})
            messages.append({"role":"tool","tool_call_id":tc.id,"content":json.dumps(result,ensure_ascii=False,default=str)[:12000]})
    raise RuntimeError('Agent reached the maximum tool-calling rounds. Try a narrower question.')


# ---- No-key fallback planner (added in the updated version) ---------------------------------
import re as _re
from kpis import COMPLAINT_RULES

_RECS = {
    "Delivery": "review courier performance and delivery-time promises",
    "Battery": "investigate battery performance and the battery-life claims",
    "Product quality": "run a quality inspection and review returns for defect patterns",
    "Customer support": "improve support response time and first-contact resolution",
    "Price / value": "review pricing against the value customers perceive",
    "Software / app": "prioritise bug fixes for the app or software issues",
    "Connectivity": "test pairing/connection stability across devices",
}


def rule_based_agent(question, history, kpis, rows):
    """Runs the SAME Python tools over several rounds without an LLM. Returns (answer, label, traces)."""
    traces = []

    def run(rnd, name, fn, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            result, status = fn(*args, **kwargs), "success"
        except Exception as exc:  # tool failure is reported, never crashes the page
            result, status = {"error": str(exc)}, "error"
        traces.append({"round": rnd, "tool": name, "args": json.dumps(kwargs or {}, default=str)[:120],
                       "status": status, "duration_ms": round((time.perf_counter() - t0) * 1000, 1)})
        return result

    names = [p["product"] for p in kpis.get("by_product", [])]
    find = lambda text: next((n for n in names if n.lower() in text.lower()), None)
    m = question.lower()
    product = find(question)
    if product is None and _re.search(r"\b(it|its|that product|this product|they|their)\b", m):
        for h in reversed(history):  # conversation context from earlier turns
            product = find(h.get("content", ""))
            if product:
                break
    k = run(1, "get_business_kpis", agent_tools.get_business_kpis, kpis)
    perf = run(1, "get_product_performance", agent_tools.get_product_performance, kpis, product=product or "")
    out = [f"Overall: {k['total_reviews']} reviews, net sentiment {k['net_sentiment_score']} "
           f"({k['sentiment_pct']['positive']}% positive, {k['sentiment_pct']['negative']}% negative)."]
    if _re.search(r"\baverage|mean\b", m):
        avg = run(1, "calculate_average", agent_tools.calculate_average, kpis.get("by_product", []), field="negative_rate")
        out.append(f"Average negative rate across {avg.get('products_in_calculation')} product(s): {avg.get('average')}%.")
    target = product or k.get("highest_risk_product")
    row = next((p for p in perf.get("products", []) if p["product"] == target), None)
    if row:
        out.append(f"{target}: {row['reviews']} reviews, negative rate {row['negative_rate']}%, net sentiment "
                   f"{row['net_sentiment']}" + (" (highest-risk product)." if not product else "."))
    comp = run(2, "get_complaint_analysis", agent_tools.get_complaint_analysis, kpis)
    cats = comp.get("complaint_categories", [])
    if cats:
        out.append("Complaint categories (overall, keyword-based): " + ", ".join(f"{c['category']} ({c['count']})" for c in cats[:4]) + ".")
    top = cats[0]["category"] if cats else None
    query = " ".join(COMPLAINT_RULES[top][:4]) if top in COMPLAINT_RULES else "problem poor disappointed"
    ev = run(3, "search_customer_feedback", agent_tools.search_customer_feedback, rows, query=query,
             product=target or "", limit=4)
    matches = [x for x in ev.get("matches", []) if x["sentiment"] in ("negative", "mixed")]
    if matches:
        out.append("Supporting reviews:\n" + "\n".join(f"  ({x['product']}, {x['sentiment']}) {x['feedback']}" for x in matches))
    recs = [f"- Based on '{c['category']}' ({c['count']} complaint(s)): {_RECS[c['category']]}." for c in cats[:3] if c["category"] in _RECS]
    out.append("Recommendations (generic actions tied to the complaint categories above):\n" + "\n".join(recs) if recs
               else "No categorised complaints were found, so no recommendations are made.")
    return "\n".join(out), "Rule-based planner (no AI model); the Python tools above really ran", traces
