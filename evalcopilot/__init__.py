"""Multilingual LLM Evaluation Copilot.

A calendar and reminder agent for English, Turkish and code-switched
queries, plus the tools to measure and explain its errors.

Data flows through the package in this order:

    contracts      shared data formats (Example, ToolCall, PredictionRecord)
    dataset        load and validate labeled examples
    split          group-aware train/test split (no paraphrase leakage)
    baselines      keyword rules: the bar any model must beat
    llm_agent      the LLM agent, served by a local Ollama model
    scoring        turn one raw model output into a PredictionRecord
    evaluate       run a model over a dataset and summarize by language
    run_llm        command line entry point for the LLM agent
    error_report   tool errors grouped by guideline rule and language
    calendar_tools simulated calendar that executes tool calls
"""
