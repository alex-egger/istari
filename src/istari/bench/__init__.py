"""Inference benchmark harness: fetch weights, verify tool calling, measure throughput.

The output is not a report. It is the capability table the swarm will consume:
`weights/manifest.json` (what we actually downloaded) plus
`bench-results/*.jsonl` (what each model can do on this hardware). Benchmark
once, then let the scheduler and resource governor reason from the numbers
instead of from guesses.
"""
