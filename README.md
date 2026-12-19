# Local LLM benchmarks — AMD Strix Halo (Ryzen AI Max+ 395, 128 GB)

Benchmark results from a home-lab inference node: a Corsair AI Workstation 300
(Ryzen AI Max+ 395, Radeon 8060S iGPU `gfx1151`, 128 GB unified LPDDR5X), headless
NixOS, serving coding-agent models with llama.cpp on Vulkan/RADV.

What's here (`llama-cpp-vulkan/`):

- **`benchmark_suite.md`** — the main write-up: throughput of every candidate
  model (`llama-bench`, `llama-batched-bench`), known GPU failure modes and recovery
  on this APU, and quality evals of the "architect" (planning / review / ticket
  writing) role:
  - §1–§2: throughput per model, consolidated comparison
  - §3, §8: scripted planning prompts P1–P3 (prompts in `prompts/`, published)
  - §9–§11: real-work reviews and tickets, scored against pre-written criteria.
    The tasks come from a private project, so **their prompts, rubrics and answers
    are not published** — only the scores and general findings.
- **`bench-*.txt`, `batched-bench-*.txt`** — raw `llama-bench` / `llama-batched-bench`
  output per model.
- **`p1-*.txt` … `p3-*.txt`, `ornith-p1-p3-eval.md`** — model answers to the public
  P1–P3 prompts and their evaluation.

References to ADRs (`ADR-00xx`) point to the private infrastructure repo's decision
records; they are not part of this publication.

Measured numbers are for this one machine and the stated llama.cpp builds. One rater,
small n — see each section's caveats.
