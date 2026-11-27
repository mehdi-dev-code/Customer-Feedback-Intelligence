# V5 - V4 + Agentic AI Business Analyst
Tools: get_business_kpis, get_product_performance, get_complaint_analysis, search_customer_feedback (keyword search), calculate_average.
* With an OpenAI key: OpenAI function calling, up to 5 rounds; Python executes every tool.
* Without a key / on error: a rule-based planner runs the same tools over 3 rounds (labelled "Rule-based planner").
* Execution trace: round, tool, arguments, status, duration. Session history resolves "it/its" to the last product mentioned.
* Limits: review search is lexical, not semantic RAG (see V7 for RAG). Complaint categories are keyword rules, not verified causes.
