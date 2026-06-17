import re

with open('main.py', 'r', encoding='utf-8') as f:
    code = f.read()

# 1. Add imports
code = code.replace(
    'from engine.runner import BenchmarkRunner',
    'from engine.runner import BenchmarkRunner\nfrom engine.llm_judge import MultiModelJudge, tokenize, normalize_text\nfrom engine.retrieval_eval import RetrievalEvaluator'
)

# 2. Remove normalize_text and tokenize functions
code = re.sub(r'def normalize_text\(value: str\) -> str:.*?def tokenize\(value: str\) -> List\[str\]:.*?(?=def load_dataset)', '', code, flags=re.DOTALL)

# 3. Remove ExpertEvaluator and MultiModelJudge classes
code = re.sub(r'class ExpertEvaluator:.*?class MultiModelJudge:.*?(?=async def run_benchmark_with_results)', '', code, flags=re.DOTALL)

# 4. Update run_benchmark_with_results and add cost logic
old_run = '''async def run_benchmark_with_results(agent_version: str, dataset: List[Dict], corpus: LocalCorpus):
    print(f"Starting benchmark for {agent_version} ({len(dataset)} cases)...")
    runner = BenchmarkRunner(BenchmarkAgent(agent_version, corpus), ExpertEvaluator(), MultiModelJudge())
    results = await runner.run_all(dataset)
    total = len(results)
    pass_count = sum(1 for result in results if result["status"] == "pass")
    avg_latency = sum(result["latency"] for result in results) / total'''

new_run = '''async def run_benchmark_with_results(agent_version: str, dataset: List[Dict], corpus: LocalCorpus):
    print(f"Starting benchmark for {agent_version} ({len(dataset)} cases)...")
    runner = BenchmarkRunner(BenchmarkAgent(agent_version, corpus), RetrievalEvaluator(), MultiModelJudge())
    results = await runner.run_all(dataset)
    total = len(results)
    pass_count = sum(1 for result in results if result["status"] == "pass")
    avg_latency = sum(result["latency"] for result in results) / total

    # Estimate tokens and costs (Assume 1 word ~ 1.33 tokens)
    total_input_words = sum(len(c["question"].split()) + len(c.get("context", "").split()) for c in dataset)
    total_output_words = sum(len(r["agent_response"].split()) for r in results)
    total_input_tokens = int(total_input_words * 1.33)
    total_output_tokens = int(total_output_words * 1.33)
    estimated_cost_usd = round((total_input_tokens / 1_000_000) * 0.15 + (total_output_tokens / 1_000_000) * 0.60, 5)'''

code = code.replace(old_run, new_run)

# 5. Update the estimated_cost_usd field
code = code.replace('"estimated_cost_usd": 0.0,', '"estimated_cost_usd": estimated_cost_usd,')

with open('main.py', 'w', encoding='utf-8') as f:
    f.write(code)
print('Refactoring main.py completed.')
