## Performance Benchmarking

The application supports multiple LLM providers through
a configurable provider architecture and automatic fallback.

Three benchmark trials were conducted per provider.

### Benchmark Results

| Provider | Model | Avg Response Time | Avg TTFT | Success Rate |
|---|---|---:|---:|---:|
| Groq | openai/gpt-oss-120b | 1.008 s | 0.415 s | 100% |
| NVIDIA | nvidia/nemotron-3-ultra-550b-a55b | 12.464 s | 3.814 s | 100% |
| Gemini | gemini-2.5-flash | N/A | N/A | 0% |

### Observations

- Groq demonstrated the lowest average response latency
  in the initial three-trial experiment.
- NVIDIA successfully generated responses but exhibited
  higher latency and more variation.
- Gemini requests failed because billing was unavailable
  for the configured project's free tier.

### Benchmark Methodology

- Three trials per configured provider.
- Identical system and user prompts.
- Non-streaming response latency measured separately.
- Streaming Time to First Token (TTFT) measured separately.
- Input and output token usage recorded where reported.
- Results exported to benchmark_results.csv.

These are preliminary measurements and may vary
depending on network conditions, provider load and model output.