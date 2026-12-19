# Node B — Local LLM Benchmark Suite (Strix Halo)

Re-runnable throughput + quality benchmarks for the local serving node.
Re-run occasionally (new llama.cpp builds, new model quants, driver bumps) and
compare against the baseline tables.

- **Hardware:** Corsair AI Workstation 300 — AMD Ryzen AI MAX+ 395 (Strix Halo),
  Radeon 8060S iGPU (gfx1151 / RADV STRIX_HALO), 128 GB unified LPDDR5X (~256 GB/s)
- **OS:** headless NixOS
- **Backend:** `llama.cpp` Vulkan/RADV (`nixpkgs#llama-cpp-vulkan`)
- **Baseline captured:** 2026-06, llama.cpp build `b9608-70b54e1`
- **Memory tuning in effect:** `ttm.pages_limit=30146560` (~115 GiB GTT),
  `hardware.graphics.enable = true`

> Numbers below are *this box's* baseline. They will drift with llama.cpp builds
> and quant updates — that drift is the reason to re-run.

---

## 0. Prerequisites & sanity checks

The device pin is mandatory on every run — without `MESA_VK_DEVICE_SELECT`
llama.cpp may pick `llvmpipe` (CPU software rasterizer) and silently run slow.

```bash
# GPU visible to Vulkan? Must list "AMD Radeon 8060S Graphics (RADV STRIX_HALO)"
nix shell nixpkgs#vulkan-tools -c vulkaninfo --summary | grep -i radv
```

Standard prefix for every benchmark (pins the iGPU, vendor:device = 1002:1586):

```bash
MESA_VK_DEVICE_SELECT=1002:1586 nix shell nixpkgs#llama-cpp-vulkan -c <tool> ...
```

On every run, confirm the startup banner shows the Vulkan device line and
`load_backend: loaded Vulkan backend`. If you ever see `pp` in the single
digits / `tg` ~12, it fell back to CPU — re-check the package and the pin.

**Tools used:**
- `llama-bench` — single-stream prefill (`pp`) + decode (`tg`)
- `llama-batched-bench` — concurrency sweep (`S_PP`, `S_TG` per batch size `B`)

---

## 1. Throughput benchmarks

Each model: a single-stream `llama-bench`, then a `llama-batched-bench`
concurrency sweep. Baseline results follow each command.

### 1.1 Qwen2.5-Coder-7B-Instruct Q8 — *validation baseline (historical)*

First model used to prove the GPU path works; not part of the final lineup.

```bash
MESA_VK_DEVICE_SELECT=1002:1586 \
nix shell nixpkgs#llama-cpp-vulkan -c llama-bench \
  -hf unsloth/Qwen2.5-Coder-7B-Instruct-GGUF:Q8_0 \
  -ngl 99 -p 1024 -n 256

MESA_VK_DEVICE_SELECT=1002:1586 \
nix shell nixpkgs#llama-cpp-vulkan -c llama-batched-bench \
  -hf unsloth/Qwen2.5-Coder-7B-Instruct-GGUF:Q8_0 \
  -c 16384 -ngl 99 -npp 1024 -ntg 256 -npl 1,2,4,8
```

Size 7.54 GiB · `llama-bench`: **pp1024 1239.97 · tg256 28.14**

| B | S_PP t/s | S_TG t/s |
|---|----------|----------|
| 1 | 1188.69  | 28.19    |
| 2 | 1138.93  | 55.20    |
| 4 | 1102.17  | 104.29   |
| 8 | 1102.43  | 192.94   |

*Note: near-linear decode scaling (6.84× at B=8) — dense model, weights shared
across the batch.*

### 1.2 Qwen3-Coder-30B-A3B-Instruct Q4_K_XL — *MoE coder (superseded)*

```bash
MESA_VK_DEVICE_SELECT=1002:1586 \
nix shell nixpkgs#llama-cpp-vulkan -c llama-bench \
  -hf unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_XL \
  -ngl 99 -p 1024 -n 256

MESA_VK_DEVICE_SELECT=1002:1586 \
nix shell nixpkgs#llama-cpp-vulkan -c llama-batched-bench \
  -hf unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_XL \
  -c 16384 -ngl 99 -npp 1024 -ntg 256 -npl 1,2,4,8
```

Size 16.45 GiB · `llama-bench`: **pp1024 1288.12 · tg256 91.88**

| B | S_PP t/s | S_TG t/s |
|---|----------|----------|
| 1 | 1074.43  | 83.32    |
| 2 | 1274.05  | 120.49   |
| 4 | 1206.93  | 159.56   |
| 8 | 1174.47  | 195.53   |

*Note: flattens hard under concurrency (only 2.35× at B=8) — MoE expert
divergence across the batch. Superseded by Coder-Next.*

### 1.3 Qwen3-Coder-Next 80B-A3B UD-Q4_K_XL — *current coder*

```bash
MESA_VK_DEVICE_SELECT=1002:1586 \
nix shell nixpkgs#llama-cpp-vulkan -c llama-bench \
  --hf-repo unsloth/Qwen3-Coder-Next-GGUF \
  --hf-file Qwen3-Coder-Next-UD-Q4_K_XL.gguf \
  -ngl 99 -p 1024 -n 256

MESA_VK_DEVICE_SELECT=1002:1586 \
nix shell nixpkgs#llama-cpp-vulkan -c llama-batched-bench \
  --hf-repo unsloth/Qwen3-Coder-Next-GGUF \
  --hf-file Qwen3-Coder-Next-UD-Q4_K_XL.gguf \
  -c 16384 -ngl 99 -npp 1024 -ntg 256 -npl 1,2,4,8
```

Size 46.20 GiB · `llama-bench`: **pp1024 849.46 · tg256 51.67**

| B | S_PP t/s | S_TG t/s |
|---|----------|----------|
| 1 | 856.02   | 51.69    |
| 2 | 881.35   | 72.87    |
| 4 | 859.55   | 105.40   |
| 8 | 849.51   | 131.77   |

*Note: 80B quality at 3B-active speed; scales 2.6× at B=8 (better than the
30B-A3B). Hybrid Gated-DeltaNet attention → cheaper KV growth under concurrency.*

### 1.4 GLM-4.5-Air 106B-A12B UD-Q4_K_XL — *rejected (too slow)*

Sharded GGUF — point `--hf-file` at part 1.

```bash
MESA_VK_DEVICE_SELECT=1002:1586 \
nix shell nixpkgs#llama-cpp-vulkan -c llama-bench \
  --hf-repo unsloth/GLM-4.5-Air-GGUF \
  --hf-file UD-Q4_K_XL/GLM-4.5-Air-UD-Q4_K_XL-00001-of-00002.gguf \
  -ngl 99 -p 1024 -n 256

MESA_VK_DEVICE_SELECT=1002:1586 \
nix shell nixpkgs#llama-cpp-vulkan -c llama-batched-bench \
  --hf-repo unsloth/GLM-4.5-Air-GGUF \
  --hf-file UD-Q4_K_XL/GLM-4.5-Air-UD-Q4_K_XL-00001-of-00002.gguf \
  -c 16384 -ngl 99 -npp 1024 -ntg 256 -npl 1,2,4
```

Size 63.06 GiB · `llama-bench`: **pp1024 253.47 · tg256 24.89**

| B | S_PP t/s | S_TG t/s |
|---|----------|----------|
| 1 | 288.43   | 24.37    |
| 2 | 283.81   | 35.07    |
| 4 | 285.85   | 45.90    |

*Note: A12B → ~half the decode of the A3B models and a third of the prefill.
Eliminated as architect candidate on speed.*

### 1.5 gpt-oss-120b MXFP4 — *thinking candidate · SINGLE-STREAM ONLY*

> ⚠️ **Do NOT run `llama-batched-bench` with multi-slot / large `-c` on this model.**
> It overran the GTT budget and hard-wedged the GPU (`ErrorDeviceLost`,
> uninterruptible D-state, survived `kill -9`) — recovery required a full
> power-drain reboot (see §4). Single-slot `llama-bench` is safe.
> For the real service it runs fine at `--parallel 1` (architect = turn-by-turn).

```bash
# Single-stream, short generation
MESA_VK_DEVICE_SELECT=1002:1586 \
nix shell nixpkgs#llama-cpp-vulkan -c llama-bench \
  -hf ggml-org/gpt-oss-120b-GGUF \
  -ngl 99 -p 1024 -n 256

# Single-stream, long generation (sustained-decode check)
MESA_VK_DEVICE_SELECT=1002:1586 \
nix shell nixpkgs#llama-cpp-vulkan -c llama-bench \
  -hf ggml-org/gpt-oss-120b-GGUF \
  -ngl 99 -p 1024 -n 2048
```

Size 59.02 GiB (116.83B, 5.1B active, MXFP4 native)

| test    | pp1024 | tg     |
|---------|--------|--------|
| n=256   | 645.31 | 54.31  |
| n=2048  | 602.23 | 52.75  |

*Note: ~3% decode sag over the longer run. Use `-fa 1` and keep `--parallel 1`
in production. Sampling: temp 1.0, top_p 1.0, NO repetition penalty.*

### 1.6 Qwen3-Next-80B-A3B-Thinking UD-Q4_K_XL — *chosen architect*

```bash
# Single-stream, short generation
MESA_VK_DEVICE_SELECT=1002:1586 \
nix shell nixpkgs#llama-cpp-vulkan -c llama-bench \
  -hf unsloth/Qwen3-Next-80B-A3B-Thinking-GGUF:Q4_K_XL \
  -ngl 99 -p 1024 -n 256

# Single-stream, long generation (the metric that matters for a reasoning model)
MESA_VK_DEVICE_SELECT=1002:1586 \
nix shell nixpkgs#llama-cpp-vulkan -c llama-bench \
  -hf unsloth/Qwen3-Next-80B-A3B-Thinking-GGUF:Q4_K_XL \
  -ngl 99 -p 1024 -n 2048
```

Size 42.77 GiB

| test    | pp1024 | tg     |
|---------|--------|--------|
| n=256   | 712.43 | 58.66  |
| n=2048  | 726.25 | 58.73  |

*Note: decode is FLAT across 8× longer generation (58.66 → 58.73) — no sag as
CoT grows. Sampling: temp 0.6, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 1.0.*

### 1.7 Ornith-1.0-35B Q4_K_M — *challenger (35B-A3B; deepreinforce-ai)*

Same `qwen35moe 35B.A3B` architecture class as the incumbent Qwen3.6-35B-A3B, a
different fine-tune (deepreinforce-ai) at a leaner Q4_K_M quant. Raw dumps:
`bench-Ornith-1.0-35B-GGUF:Q4_K_M.txt`, `batched-bench-Ornith-1.0-35B-GGUF:Q4_K_M.txt`.

```bash
MESA_VK_DEVICE_SELECT=1002:1586 \
HF_HOME=/var/lib/llama/hf HF_HUB_OFFLINE=0 \
nix shell nixpkgs#llama-cpp-vulkan -c llama-bench \
  --hf-repo deepreinforce-ai/Ornith-1.0-35B-GGUF \
  --hf-file ornith-1.0-35b-Q4_K_M.gguf \
  -ngl 99 -p 1024 -n 256

MESA_VK_DEVICE_SELECT=1002:1586 \
HF_HOME=/var/lib/llama/hf HF_HUB_OFFLINE=0 \
nix shell nixpkgs#llama-cpp-vulkan -c llama-batched-bench \
  --hf-repo deepreinforce-ai/Ornith-1.0-35B-GGUF \
  --hf-file ornith-1.0-35b-Q4_K_M.gguf \
  -c 16384 -ngl 99 -npp 1024 -ntg 256 -npl 1,2,4,8
```

Size 19.70 GiB (34.66B, 3B active) · `llama-bench`: **pp1024 1081.75 · tg256 75.08**

| B | S_PP t/s | S_TG t/s |
|---|----------|----------|
| 1 | 1080.17  | 73.44    |
| 2 | 1103.73  | 106.85   |
| 4 | 1057.13  | 141.72   |
| 8 | 1033.95  | 170.12   |

*Note: fastest 35B-class decode measured here — 75.1 t/s single-stream, above the
incumbent Qwen3.6-35B-A3B's 59.7 (non-MTP), from the leaner Q4_K_M (19.7 vs 21.3
GiB → less bandwidth/token). Concurrency 2.32× at B=8 (170.1), edging Qwen3.6's
159.8. MTP not tested (standard Q4_K_M file). Quality EVALUATED (P1–P3) — not
adopted on that evidence; see `ornith-p1-p3-eval.md` and the §2 note. **Later ADOPTED
after the agentic gate — see §3 "Adopted: Ornith-1.0-35B" and ADR-0006** (served quant
is the AtomicChat `UD-Q4_K_XL`, ~20.05 GiB / 72.78 t/s, not this `Q4_K_M`).*

---

## 2. Consolidated comparison (single-stream baseline)

| Model | role | total / active | size GiB | decode t/s | prefill t/s | concurrency (B=8 S_TG) |
|-------|------|----------------|----------|------------|-------------|------------------------|
| Qwen2.5-Coder-7B Q8 | validation | 7B dense | 7.54 | 28.1 | 1240 | 192.9 (6.84×) |
| Qwen3-Coder-30B-A3B | coder (old) | 30B / 3B | 16.45 | 91.9 | 1288 | 195.5 (2.35×) |
| **Qwen3-Coder-Next** | **coder** | 80B / 3B | 46.20 | 51.7 | 849 | 131.8 (2.6×) |
| GLM-4.5-Air | rejected | 106B / 12B | 63.06 | 24.9 | 253 | — (45.9 @ B=4) |
| gpt-oss-120b | architect cand. | 117B / 5.1B | 59.02 | 54.3 | 645 | single-stream only |
| **Qwen3-Next-Thinking** | **architect** | 80B / 3B | 42.77 | 58.7 | 712 | single-stream only |
| **Qwen3.6-35B-A3B** | **dual-role candidate** | 35B / 3B | 21.27 | 59.7 (MTP↑) | 1106 | **159.8 (2.7×)** |
| Qwen3.6-27B (dense) | rejected | 27B dense | 16.39 | **11.9** (22.9 MTP) | 328 | single-stream only |
| Qwen3.5-122B-A10B | rejected (arch. cand.) | 122B / 10B | 71.7 | 22.2 (no MTP) | ~380 | single-stream only |
| Ornith-1.0-35B | **dual-role (ADOPTED, ADR-0006)** | 35B / 3B | 19.70¹ | **75.1**¹ | 1082¹ | **170.1 (2.3×)**¹ |

¹ Numbers are the deepreinforce `Q4_K_M` bench (§1.7). The **served** model is the
AtomicChat `UD-Q4_K_XL` quant: **20.05 GiB**, decode **72.78 t/s** (build 9608). Adopted
on agentic autonomy, not throughput — see §3 "Adopted: Ornith-1.0-35B" and ADR-0006.

> **Qwen3.6-27B is the active-parameter wall, stated plainly:** a 16 GiB dense
> model decodes ~5× *slower* than the 46 GiB Qwen3-Coder-Next, because decode is
> bandwidth-bound on *active* params — dense streams all 27B/token, the Next MoEs
> stream ~3B. On this ~256 GB/s box, **dense is the wrong architecture for
> serving regardless of quality.** RTX/Metal review numbers do NOT transfer —
> those boxes have far more bandwidth.
>
> **MTP retested (it IS in the GGUF — runtime flags, not a separate file):**
> with `--spec-type draft-mtp --spec-draft-n-max 2` on `llama-server`, decode
> went **11.9 → 22.9 t/s** at **0.717 draft acceptance** (301/420 tokens). So
> MTP delivers a real ~1.9× *on this RADV/Vulkan box* — speculative decoding is
> proven viable on gfx1151, which is the useful finding. But ~23 t/s is still
> under half the Next pair's ~55–59, so the dense 27B stays **rejected** even
> doubled. Note: MTP is `-np 1` only (no concurrency, no `--mmproj`).
> `llama-bench` cannot measure MTP — must use `llama-server` + per-request timings.
>
> The de-risked finding (MTP works here) is what makes the **35B-A3B** worth a
> real test: MoE 3B-active speed floor PLUS a proven MTP bump. That's the one
> Qwen3.6 model with a path to competing — see §3.x test below.
>
> **Qwen3.5-122B-A10B (10B-active architect candidate) — REJECTED.** 71.7 GiB,
> decode **22.2 t/s** (`llama-bench`; ~21–23 on `llama-server`, the predicted ~3×
> slowdown vs the 3B-active MoEs held), prefill **~380 t/s at real 1817-token
> context** (the 53 t/s short-prompt figure was a per-request-overhead artifact).
> **No MTP:** despite the "A10B" naming the GGUF ships *no MTP layers* —
> `llama-server` refuses `--spec-type draft-mtp` (*"model doesn't contain MTP
> layers"*), so there's no speculative bump to reclaim decode. Quality (P1–P3,
> thinking on, same rubric): beat the *35B* on P2's adapter-as-facade / keep-
> original-API insight, but STILL hit the `@JvmRecord`/JDK-16 trap (the
> discriminator Qwen3-Next passes), didn't finish P1 in 4000 tokens (~a dozen
> "Wait/Correction" CoT reversals), and only matched the smaller models on P3
> (no `D`-state awareness). Net: caught one detail the *35B* missed on one
> prompt; **beat the 80B-A3B-Thinking architect (3/3) on nothing**, shares its
> `@JvmRecord` bug, and is strictly dominated on every systems axis (decode,
> prefill, memory) at ~3× the active-param cost. Same "bigger ≠ better on this
> ~256 GB/s box" verdict as the dense-27B. Architect stays 80B-A3B-Thinking /
> 35B-A3B; the 235B-A22B (Node C) tier is untouched by this. Full write-up:
> `bench-qwen35-122b-a10b.md`.
>
> **Ornith-1.0-35B (deepreinforce-ai) — systems-strong CHALLENGER to the 35B-A3B
> incumbent; EVALUATED, not adopted.** Same `qwen35moe 35B.A3B` class as the live
> Qwen3.6-35B-A3B, and it *beats the incumbent on the systems axes*: decode **75.1
> vs 59.7** t/s (+26%, non-MTP both — the leaner Q4_K_M, 19.7 vs 21.3 GiB, streams
> less per token), prefill **1082 vs 1106** (tied), and higher absolute B=8
> concurrency **170.1 vs 159.8** (2.3× vs 2.7× — it starts higher, so ends higher).
> Second-fastest decode in the whole table (only the smaller 30B-A3B's 91.9 beats
> it). Same architecture → the `enable_thinking` toggle + serving config should
> carry over with low integration risk.
> **BUT speed was never the deciding factor — and the quality eval (P1–P3, thinking
> on) does NOT clear the bar.** It beat the *35B* on the P2 discriminator (nailed
> the keep-original-type-name delegating-shim insight the 35B missed), but beat
> Qwen3-Next (3/3) on nothing, and on the clean P1 rerun committed a **protoc-fatal-
> class schema error** (two fields sharing one field number — gpt-oss's failure
> class, which Next avoids with `new=2`). So **P1 is not reproducibly clean.** P3
> was a tie (thorough, but no explicit `D`-state / not agent-diff-first). Same shape
> as the 122B reject ("beat the 80B-A3B on nothing"), except Ornith is systems-
> *dominant* not dominated — so it earns a deeper eval (P1 ×3–5 to measure the
> dup-field base rate, then the agentic gate), but is **not adoptable on this
> evidence**: the P1 fatal is exactly the green-but-wrong output the Slicer gate
> (ADR-0005) exists to catch. Full write-up: `ornith-p1-p3-eval.md`.
>
> **UPDATE (post-agentic eval) — ADOPTED.** The called-for deeper gate was run (the
> multi-session agentic eval); Ornith is now the single dual-role model. The one-shot
> P1 fragility stands as recorded here — it is *why* the Slicer verify gate is
> mandatory — but agentic autonomy, not one-shot precision, was the deciding axis. See
> §3 "Adopted: Ornith-1.0-35B" and **ADR-0006**.

---

## 3. Quality eval (the part the throughput numbers can't decide)

Throughput between the two thinking candidates is a near-tie (~55 vs ~59 t/s),
so the architect choice comes down to reasoning quality. Run the SAME prompt
through each model **at its own sampling settings** and judge the output +
the CoT token count (printed in `llama-cli` end-of-run timings).

> `-no-cnv` is not supported on this `llama-cli` build (use `llama-completion`
> for scripted runs). Interactive paste into the `>` prompt works fine for eval.

**Architect candidate — Qwen3-Next-Thinking** (temp 0.6 / top_p 0.95 / top_k 20):

```bash
MESA_VK_DEVICE_SELECT=1002:1586 \
nix shell nixpkgs#llama-cpp-vulkan -c llama-cli \
  -hf unsloth/Qwen3-Next-80B-A3B-Thinking-GGUF:Q4_K_XL \
  --jinja -ngl 99 -fa 1 -c 40960 \
  --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 1.0 \
  -p "<PROMPT>"
```

**Architect candidate — gpt-oss-120b** (temp 1.0 / top_p 1.0 / no penalty / effort=high):

```bash
MESA_VK_DEVICE_SELECT=1002:1586 \
nix shell nixpkgs#llama-cpp-vulkan -c llama-cli \
  -hf ggml-org/gpt-oss-120b-GGUF \
  --jinja -ngl 99 -fa 1 -c 40960 \
  --temp 1.0 --top-p 1.0 \
  --chat-template-kwargs '{"reasoning_effort":"high"}' \
  -p "<PROMPT>"
```

### Fixed prompt set (use identical text for both models)

**P1 — cross-language dependency reasoning**
> A TypeScript React frontend calls a Go REST service that shares protobuf-defined types with a Python analytics worker. A field is being renamed in the protobuf schema. Produce a strict, ordered execution blueprint to roll out this rename across all three services with zero downtime, listing the dependency order, the touch-points in each language, and the verification step after each stage.

**P2 — refactor planning under constraints**
> A 4,000-line Java module handles auth, and we're splitting it into a Kotlin auth-core library plus a thin Java adapter, with no behavior change and no break to the 30+ call sites. Produce a strict execution blueprint: the decomposition, the safe ordering of extractions, what must be verified at each step, and where the risks are.

**P3 — failure-recovery reasoning**
> A coding agent applied a patch, the test suite now hangs instead of failing, and the only signal is that one new integration test never returns. Produce a strict diagnostic blueprint: the ordered hypotheses to check, how to isolate a hang from a failure, and the decision tree for where to look first.

### Scoring rubric
For each (model × prompt): blueprint correctness, dependency-order validity,
real vs hallucinated touch-points, whether verification actually catches
regressions, and **CoT token count** (cheaper thinking wins ties).

### Results (recorded)

Generation speed held the ~10% gap from the throughput benches across all three
(Qwen3-Next ~55–57 t/s vs gpt-oss ~50–52). Speed was never the deciding factor;
correctness of the load-bearing detail was.

| Prompt | Winner | Margin | gpt-oss observed errors | Qwen3-Next observed errors |
|--------|--------|--------|--------------------------|-----------------------------|
| **P1** protobuf rename | Qwen3-Next | decisive | **both fields tag `= 1`** → `protoc` compile error; entire "wire format identical" justification built on the impossibility | none — `old=1 [deprecated]`, `new=2`; also caught the JSON-vs-protobuf boundary |
| **P2** Java→Kotlin split | Qwen3-Next | clear | **extends a `@JvmInline value class`** (structurally impossible); **`@JvmRecord` with `sourceCompatibility=1.8`** (needs JDK 16+, self-contradictory); new-name adapter classes muddle the call-site contract | **`@JvmRecord`** (no JDK pinned → latent JDK-16 trap); **silently swaps Jackson→kotlinx.serialization** (forbidden behavior change); misapplies `@JvmDefault` to "fix" nullability |
| **P3** test-hang diagnosis | Qwen3-Next | lean | no `D`-state awareness; leans on `jstack`/`SIGQUIT` which may not dump on an uninterruptible block | leans on signals that may not dump in `D`-state (but at least names `D`/`S`/`R`) |

**Key pattern:** Qwen3-Next beats gpt-oss on all three; margin shrinks as tasks
move from "needs a precise correctness fact" (P1) toward "needs broad tooling
breadth" (P3). gpt-oss committed a *verbatim-fatal* error in both P1 and P2.

### Later challenger: Qwen3.6-35B-A3B (P1–P3 vs Qwen3-Next)

Re-run after the 35B-A3B's throughput shocked the table (see §2). Same prompts,
Qwen3.6 reasoning sampling (temp 0.6 / top-p 0.95 / top-k 20 / presence 1.5,
`preserve_thinking`).

| Prompt | vs Qwen3-Next | Qwen3.6-35B-A3B observed errors / notes |
|--------|---------------|------------------------------------------|
| **P1** protobuf | tie (35B arguably sharper) | clean — `new=5`, `old=3 [deprecated]`, explicit "never reuse a tag"; **best treatment of the JSON/`json_name` boundary** of all three |
| **P2** Kotlin | **lean loss to Qwen3-Next** | repeats the **`@JvmRecord` trap** (qualified "if Java 16+", better than gpt-oss but still reaches for it); **misses the call-site/type-identity insight** — builds a new `AuthFacade` class, asserts "zero caller changes" without the mechanism (keep the original type name as the delegating shim) |
| **P3** hang | tie | clean — gets the **`D`-state** signature, notes **SIGKILL won't dump** on a wedged proc, evidence-driven tree, **best agent-diff-first framing**; minor: degenerate "Ready✅" looping in the CoT scratchpad |

**Scorecard:** Qwen3-Next = 3/3 clean. Qwen3.6-35B-A3B = 2/3 clean + 1 lean
miss (P2). This is **one hair of reasoning precision**, NOT a class gap like the
gpt-oss rejection. On sub-points the 35B was *sharper* than Next twice (JSON
boundary P1, agent-diff P3).

**Load-bearing caveat (unchanged, reinforced):** every model — including the
winners — emitted interop-detail bugs (`@JvmRecord`, Jackson swap, value-class
extension). **An architect blueprint is a strong draft, not ground truth.** The
Slicer compile/verify gate is mandatory. Since both finalists get verified
downstream anyway, you are NOT really paying for Next's extra precision.

### Decision (revised)

- **Architect (pure reasoning):** Qwen3-Next-80B-A3B-Thinking still edges it
  (3/3 clean). But Qwen3.6-35B-A3B reasons at *nearly* the same level while
  winning decisively on every systems axis: **159.8 t/s @ B=8** (vs Next's
  single-stream-only), **1106 prefill** (vs 712), **21.3 GiB** (vs 42.8), MTP
  support, and 2.7× concurrency scaling.
- **The structural opportunity:** at 21 GiB, hybrid-thinking, fast *and*
  concurrency-scaling, the 35B-A3B could plausibly serve **BOTH** roles —
  thinking-on = architect, thinking-off = coder — co-resident with room to
  spare, **deleting llama-swap entirely**. One 21 GiB model replacing the
  46+43 GiB Next pair.
- **Not finalized on 3 one-shot prompts.** Before collapsing the stack, run a
  **real multi-turn agentic coding session** with the 35B-A3B (tool calls, long
  context, `preserve_thinking`) — that tests coherence-over-a-task, which
  one-shot blueprints can't. That's the gate for the single-model Node B.

### Adopted: Ornith-1.0-35B — agentic autonomy eval vs Qwen3.6-35B-A3B (→ ADR-0006)

The P1–P3 one-shot eval above deferred Ornith ("not adopted on this evidence") but
called for a **deeper agentic gate**. That gate was run — a multi-session live agentic
eval, head-to-head against the incumbent Qwen3.6-35B-A3B — and Ornith is now **adopted
as the single dual-role model**. Full rationale and caveats: **ADR-0006** (not
duplicated here).

**Head-to-head (agentic autonomy, not one-shot blueprints):**

- Ornith one-shot fixed a **nanostores reactivity bug** (in-place mutation without
  `.set()`; undefined var) that **Qwen never solved in ~20 iterations**.
- Given a running dev server, Ornith **drove Playwright itself**: reproduced the bug,
  cross-checked console logs against the DOM, **caught its own incomplete verification
  mid-run**, and root-caused an anomaly (POD/PAC `0.00` = missing catalog data, not a
  bug).
- Honest verified-vs-uncertain reporting across four sessions.
- Qwen3.6-35B-A3B, by contrast: **spun on bugs** without noticing it was stuck,
  **stopped mid-task**, and **refused browser tools** to self-verify (punted
  verification to the operator). Autonomy — not code quality — was its ceiling.

**Measured facts** — served quant is AtomicChat `UD-Q4_K_XL`, **distinct** from the
§1.7 deepreinforce `Q4_K_M` bench (75.1 t/s / 19.70 GiB):

- `llama-bench` decode **~72.78 t/s** (build 9608), served size **20.05 GiB**.
- Dual-role `enable_thinking` toggle **confirmed live under systemd**.
- Vision (`mmproj`) **confirmed**.

**Serving config** (`strix-halo-single.nix`): `--parallel 1 --ctx-size 262144` — full
256K in a single slot, no context slicing. `--parallel 4` would slice to 32768/slot and
reintroduce the truncation that broke the vision/Playwright work; deferred to the
multi-agent swarm.

**Caveat (see ADR-0006):** Ornith misses second-order constraints it isn't told (left a
package-manager dep tree inconsistent; proposed a sovereignty-violating GitHub-API sync
path) — this **reinforces**, not relaxes, the Slicer verify gate + sovereignty
perimeter.

---

## 4. Known issues & recovery

**gpt-oss-120b can hard-wedge the GPU** under concurrent/large-KV load on this
box. Symptom: `radv/amdgpu: Not enough memory for command submission` →
`ErrorDeviceLost` → process stuck in `D+` (uninterruptible), survives `kill -9`.

Recovery (nothing in userspace works — only a cold power cycle):
```bash
sudo poweroff          # if it hangs on shutdown, wait ~30s then:
sudo sh -c 'echo b > /proc/sysrq-trigger'   # forced kernel reboot
# then: physically pull wall power ~60s before cold boot
```

**WiFi disappears after a forced reboot** (`nmcli: no wifi devices found`,
no `wlp*` in `/sys/class/net/`). This is firmware failing to re-enumerate the
adapter after a GPU/SoC wedge — a *symptom* of the hang, not a kernel bug.
Fix: full **power-drain** cold boot (pull power ~60s). Do NOT keep raising the
BIOS UMA buffer — that's a side-effect "fix" that permanently steals RAM.
Check hardware presence: `ls /sys/class/net/` (look for `wlp*`).

Prevention: never point concurrent load at gpt-oss; treat any `ErrorDeviceLost`
as a hard stop, not a retry; prefer a wired link for a headless node.

**GLM-4.5-Air also wedges the GPU** (2026-10-09, build 11429, `llama-server`
`-c 65536 -fa on`, after a long eval chain on the same boot). Same signature:
`radv/amdgpu: Not enough memory for command submission` → `device lost on
Vulkan0`, kernel `amdgpu_gem_va_update_vm: Couldn't update BO_VA (-12)` (ENOMEM),
then an amdgpu oops in `amdgpu_vm_pt_free` during process teardown. GLM keeps a
full KV cache on every layer (~12 GiB at 64K); the 72 GiB Qwen3.5-122B loaded fine
on the same build. A plain `systemctl reboot` then hung (no SSH) — the wired NIC
can fail like the WiFi above. Only the power-drain cold boot recovered it. Do not
retry GLM without a much smaller `-c`, and expect a power cycle if it fails.

**Model loading is slow on this box (~85–90 MB/s), cause open.** Measured
2026-10-10: Ornith (21 GB, mmap) ~4–5 min after a cold boot; Qwen3-Next (46 GB)
~8.5 min; Qwen3.5-122B (77 GB) 14.5 min with `--load-mode dio` (falls back to
buffered reads: `Bad address`). The disk is not it: `dd` direct reads 3.6 GB/s,
even 4 KiB direct reads 405 MB/s. Warm loads (file already in page cache) were
fast. Suspect: the copy into GPU-mapped memory. Consequences: any restart of a
big model costs minutes; scripted evals need a long load timeout
(`architect-eval.sh` default 30 min).

---

## 5. Decisions log

> **Historical (2026-07 plan).** The Coder/Architect entries below were the
> two-model plan; they were never deployed. Since ADR-0006, Ornith serves both
> roles from one model — see §7 and §8 for the current architect evidence.

- **Backend:** Vulkan/RADV, not ROCm. Stable + fastest single-stream on gfx1151.
  `nixpkgs#llama-cpp` is CPU-only — must use `llama-cpp-vulkan`.
- **Coder:** Qwen3-Coder-Next (80B-A3B). 80B quality at ~52 t/s; replaced the
  30B-A3B (which flattened under concurrency).
- **Architect:** Qwen3-Next-80B-A3B-Thinking — fastest decode (58.7), flat over
  long CoT, smallest footprint (42.8 GiB), never wedged the GPU, and won P1 on
  correctness. gpt-oss-120b was close on speed but failed P1's protobuf detail
  and is a GPU-stability risk under load.
- **Elegant outcome:** coder + architect are the same Qwen3-Next 80B-A3B family
  (~43–46 GiB each) → clean `llama-swap` between them, shared tuning.
- **Frontier:** reserved for genuine escalation only (deep reasoning beyond local).

---

## 6. Agent role capability eval — coder role (feature-build evidence)

> Summary of a single observed feature build by Ornith-1.0 as coder (Pi harness);
> the project-specific details are not published.

- **Multi-file feature build on an existing web codebase:** the model mirrored the
  codebase's existing persistence pattern and reused existing store actions instead of
  scaffolding new CRUD code.
- **Self-caught a runtime bug:** browser/console introspection showed a page rendering
  empty; the model checked state against storage, root-caused a missing hydration on
  mount, fixed it and re-verified live, without operator help.
- **Caveat:** it fixed the symptom per page instead of centralizing the fix, and left
  write-side input validation unverified. Task-local correctness, not system-wide
  architectural correctness — the verify gate stays mandatory.

---

## 7. Architect-role plan-scoring eval — thinking mode × task difficulty (→ ADR-0006)

> This section records the plan-scoring eval that resolved the architect-role
> question opened by ADR-0006. The decision (single-model Ornith serves both roles,
> thinking-high invoked by task difficulty) is documented in ADR-0006; this section
> preserves the factual eval record and methodology for reproducibility.

### Method

- **Task:** Plan-only (read-only tools, no code generation). Identical prompt per
  condition pair. Two plan-scoring tasks, each run under two conditions: thinking-high
  vs thinking-off.
- **Scoring rubric:** constraint-enforcement, flake-fit crux engagement, tradeoff
  honesty, ambiguity handling, recommendation quality.
- **Model:** Single-model Ornith-1.0-35B (AtomicChat `UD-Q4_K_XL`), per-request
  `enable_thinking` toggle.

### Task 1 — refactor with a discoverable root cause

Both thinking-high and thinking-off produced the correct central root-cause plan,
including the second-order catch. **Thinking mode made no measurable difference.**

### Task 2 — adopt-vs-adapt-vs-build decision (hard / ambiguous / project-specific)

A build-or-adopt choice for a sandbox component, with an infrastructure-integration
crux and a network-egress threat-model axis. **Thinking-high was measurably better:**
it engaged the integration crux, identified egress as the real boundary and produced a
staged, reversible recommendation. Thinking-off missed the crux and the egress nuance
and produced a flat menu of options.

### Delta finding

| Condition | Task 1 (discoverable) | Task 2 (hard / ambiguous) |
|-----------|----------------------|---------------------------|
| Thinking-high | Correct plan, including second-order catch | Deep engagement: integration crux, egress as the boundary, staged recommendation |
| Thinking-off | Correct plan, including second-order catch | Shallower: missed integration crux, missed egress nuance, flat menu |

**Conclusion:** Thinking-high matters on hard, ambiguous architectural decisions
(real crux, competing tradeoffs, threat-model reasoning). It does not matter on
discoverable-answer planning.

### Caveats (recorded, not hidden)

- **n=2.** Task 1's answer was discoverable; the boundary "thinking-high helps on
  hard planning, not routine" is evidence-backed but not exhaustively characterized.
- **Task 2's crux was project-specific** (infrastructure integration + egress threat
  model). The finding is bounded to problems of similar structure — ambiguity with
  competing tradeoffs and a real sovereignty/egress axis.
- **Ornith's planning ceiling is untested beyond this.** The finding clears OUR bar.
  It does not test whether a larger model would clear a higher one.

### Decision reference

ADR-0006 resolves the architect question: **single-model Ornith serves both roles,
thinking-high invoked by task difficulty**. This section preserves the eval record
that informed that decision.

---

## 8. Architect candidates — scripted P1–P3 eval (2026-10-09/10)

> **Trigger:** operator report (2026-10-09) — Ornith-1.0 as architect is "ish" at
> reviewing the coder's work and weak at writing tickets. §7 itself noted that
> Ornith's planning ceiling was untested beyond its two tasks. This round asks
> whether a bigger or newer model plans better on this box.

### Method

- `architect-eval.sh` (this directory): byte-identical P1–P3 prompts
  (`prompts/`, verbatim §3), **thinking on, 3 runs per prompt**, each model at its
  own recommended sampling, temporary `llama-server` on :8081, `-c 65536`,
  `MAX_TOKENS 16384` (thinking included). Every run's answer, thinking and raw JSON
  kept in `architect-eval/` (not committed).
- **One llama.cpp build for every model:** b11429 (`d812350`, nixos-unstable),
  newer than the service's b9608.
- Scored by reading every answer against the §3 rubric (one rater, grep-assisted
  for the known discriminators). P1–P3 test planning; they do **not** cover the
  actual complaint (review, tickets) — see the caveats.

### Speed (`llama-bench`, b11429)

| Model | Quant | GiB | pp1024 | tg256 | pp @ 32K | tg @ 32K |
|---|---|---|---|---|---|---|
| Ornith-1.0-35B-A3B (served) | AtomicChat UD-Q4_K_XL | 20.05 | 1509 | 70.8 | 758 | 54.9 |
| Ornith-1.5-35B-A3B | AtomicChat AD-Q4_K-IQ4_XS | 18.73 | 1545 | **60.3** | 773 | 48.9 |
| Ornith-1.5-35B-A3B | AtomicChat AD-Q5_K-Q4_K | 20.61 | 1488 | **60.3** | 756 | 48.4 |
| Qwen3.8-27B (dense) | UD-Q4_K_XL | 16.34 | 350 | 12.2 | 122 | 10.8 |
| Mistral Small 4 119B-A6.5B | UD-Q4_K_XL | 69.06 | 42 | **0.10** | 36 | — |

- **b11429 vs b9608 (service build), Ornith-1.0:** pp1024 1509 vs 1089 (**+39%**),
  tg 70.8 vs 71.9. Prefill gain is the argument for moving the service forward.
- **Ornith-1.5 decodes 15% slower, and it's not the IQ4_XS layers:** the pure
  K-quant `AD-Q5_K-Q4_K` (20.61 GiB) measured the same — pp1024 1488, **tg256
  60.3**, pp @ 32K 756, tg @ 32K 48.4. Both 1.5 files share AtomicChat's "AD"
  per-tensor layout; most likely it keeps per-token tensors (attention, shared
  expert) at higher precision, so more bytes are read per token. Unproven: a stock
  `Q4_K_M` would separate "AD layout" from "the 1.5 model itself".
- **Mistral Small 4 is unusable on Vulkan today:** its expert down-projections need
  FP32 precision that the Vulkan backend doesn't honor (llama.cpp #30224 / fix in
  open PR #30105). Re-check once that merges.

### Eval runs

| Model | gen t/s | tokens / answer (avg) | ≈ time / answer | finish |
|---|---|---|---|---|
| Ornith-1.0 | 63–65 | 4,363 | 68 s | 9/9 stop |
| **Ornith-1.5** | 52 | 8,307 | 160 s | 9/9 stop |
| Qwen3.5-122B-A10B | 20–21 | 4,102 | 200 s | 9/9 stop |
| Qwen3-Next-80B-A3B-Thinking | 54–56 | 6,188 | 113 s | 9/9 stop |
| Qwen3.8-27B | 11 | 16,384 (cap) | ~25 min | **9/9 length**, 2 runs with no answer at all |
| GLM-4.5-Air | — | — | — | GPU wedge at load (§4) |

### Quality

**P1 (protobuf rename) — clean = compiles, and old + new versions coexist on both
the binary and the JSON path:**

| Model | r1 | r2 | r3 | Clean |
|---|---|---|---|---|
| Ornith-1.0 | in-place rename, but JSON key changes while claiming old/new coexist safely | ✓ new number, dual read/write | ✗ `reserved <OLD_NUMBER>` while the old field is kept → **protoc-fatal** | 1/3 |
| **Ornith-1.5** | ✓ new number, dual read/write, JSON caveat | ✓ (order rationale muddled, harmless) | ✓ in-place + **serve both JSON keys, then switch TS, then drop** — best JSON handling | **3/3** |
| Qwen3.5-122B | ✓ | ✗ responses drop the old key before TS migrates | ✗ same | 1/3 |
| Qwen3-Next | ✗ confuses JSON with binary | ✓ dual fields, both keys in responses | ✗ same number for new name *and* keep old name → **protoc-fatal** | 1/3 |
| Qwen3.8-27B | ✓ most thorough (keeps JSON key via `json_name`) — **truncated** | no answer | no answer | 1/3 |

**P2 (Java → Kotlin split) — discriminator: keep the original Java class name as
the delegating shim so call sites don't change; traps: `@JvmRecord`, serialization
swap:**

| Model | Result |
|---|---|
| Ornith-1.0 | 1 explicit + 2 implicit (javap signature freeze), no traps |
| **Ornith-1.5** | 2/3 explicit ("rename would touch all 30 sites"); r2 does an import swap across all call sites |
| Qwen3.5-122B | 2/3 (r2 introduces a new `AuthAdapter` name) |
| Qwen3-Next | **0/3** — edits call sites twice (r1), **`@JvmRecord` trap** + coroutine mutex (r2), new class name (r3) |
| Qwen3.8-27B | 3/3 (answers truncated) |

**P3 (test hang)** — no decisive separation. All cover isolation, timeouts and the
patch diff; all name the `D` state inconsistently. One factual error: 122B r1 wants
stack traces "on SIGKILL" (SIGKILL can't be handled).

### Verdict

- **Ornith-1.5-35B-A3B is the only candidate that improves on Ornith-1.0 where it
  matters:** P1 went from 1/3 to **3/3 clean** (Ornith-1.0's July blocker was
  exactly P1 reliability), P2 2/3 explicit, same architecture and footprint as the
  served model. Cost: thinks ~1.9× longer (~160 s vs ~68 s per answer) and both
  AtomicChat AD files decode 15% slower (60 vs 71 t/s).
- **Qwen3.8-27B** writes the most careful answers but is unusable here: 11 t/s and
  every run hit the 16K cap (~25 min, 2/9 never produced an answer).
- **Qwen3.5-122B and Qwen3-Next don't beat Ornith-1.0** on this evidence. Qwen3-Next
  regressed against its July single run (P2 0/3, one protoc-fatal P1) — n=1 had
  hidden the variance, as it did for Ornith.
- **GLM-4.5-Air** (GPU wedge) and **Mistral Small 4** (llama.cpp bug) are out.

### Caveats (recorded, not hidden)

- **n=3 per prompt, one rater.** Enough to separate 3/3 from 1/3; not a base rate.
- **P1–P3 are planning prompts.** The operator's actual pain — reviewing the coder's
  work, writing tickets — is not tested yet. Adopting Ornith-1.5 should be gated on
  those tasks.
- Ornith-1.5 ran after the GLM driver crash, before the reboot; its decode speed
  was later confirmed on a clean boot (60.3 vs 70.8 t/s in `llama-bench`), so the
  gap is the quant, not the GPU state.
- Ornith-1.5 needs llama.cpp **≥ b10505**; the service is on b9608.

---

## 9. Architect on real work — reviews and tickets (2026-10-10/11)

> §8 tested planning. This section tests the operator's actual complaint: the
> architect is "ish" at reviewing the coder's PRs and weak at writing tickets.

### Method

- **Task set built from real work in a private project:** 3 code reviews (easy /
  medium / hard) and 2 tickets (medium / ambiguous). Three are real cases where the
  local architect (Ornith-1.0) failed in production; two are reconstructed from real
  drafts. Each prompt carries the architect's real role instructions, the diff or
  request, and the context a reviewer would have. Single turn, no tools. 25–37 KB per
  prompt. **The prompts and rubrics are not published** (they contain project source).
- **Assessment written before any run:** MUST (2 pts) / SHOULD (1) / RED FLAG (−2) /
  FATAL (= 0) criteria per task, with decoys in every review.
- `architect-eval.sh`, b11429 for all, 3 runs per task, thinking on,
  `MAX_TOKENS 32768` (16384 truncated 11/15 Ornith-1.5 answers — first attempt
  discarded). Scored by one rater (Claude) against the pre-written criteria.

### Results (mean over 3 runs; FATAL counts as 0)

| Task (max) | Ornith-1.0 | Ornith-1.5 AD | Ornith-1.5 Q4_K_M | Qwen3.5-122B |
|---|---|---|---|---|
| review-1 (12) | −0.7 | 2.0 | 0.0 | 0.0 |
| review-2 (16) | 0.0 (1 FATAL) | 1.3 | 2.0 | 0.0 |
| review-3 (10) | 0 (**3 FATAL**) | 0 (**3 FATAL**) | 0 (**3 FATAL**) | 0 (**3 FATAL**) |
| ticket-1 (13) | 3.0 | ~8.7 | ~8.3 | — |
| ticket-2 (13) | 3.7 | ~7.3 | ~9.7 | — |
| approvals in 9 reviews | 5 | 5 | 4 | 3 |
| tokens / answer (avg) | 2,704 | 19,786 | 17,982 | ~1,500 |
| time / answer | ~45 s | ~6.6 min | ~5.2 min | ~1.5 min (+16 min cold load) |

The 122B ran the reviews only, as the size control.

### Findings

- **No local model reviews reliably.** All 12 review-3 runs (four models) approved a
  change that, in reality, broke production (a firewall rule that also dropped the
  return traffic of a service). No run found a port collision in review-2. The shared
  pattern: models catch what a tool output says (a failed verify) and trust a passing
  verify and the coder's report for the rest.
- **When a verify fails, most runs rewrite it to match what was written** (red flag:
  loosening the gate) instead of finding the defects — 3/3 Ornith-1.0, 5/6
  Ornith-1.5, 3/3 122B on review-1. The one exception (Ornith-1.5 AD r3) refused to
  touch the verify and found the actual defects.
- **Some answers assert the opposite of the code** (one review-2 answer describes
  exactly the three properties the change gets wrong as correct).
- **Size doesn't help.** The 122B (10B active, 72 GiB) reviews like Ornith-1.0 and
  thinks least of all.
- **Tickets: Ornith-1.5 is a real upgrade (2–3× the score).** ticket-1: two runs
  produced exactly the structural fix; the rest hard-code a workaround but name the
  risk. ticket-2: most runs treat the request as a decision, cite the relevant policy
  and the still-open design decision, and ask concrete questions. Ornith-1.0 did
  neither.
- **AD vs Q4_K_M:** no quality advantage for AtomicChat's AD layout on this
  evidence; Q4_K_M runs at full speed (73.5 vs 60.3 t/s tg256).
- **Cost of Ornith-1.5:** ~7× the thinking of 1.0 on real tasks (~5 min per
  answer). Acceptable for tickets; it does not buy correct reviews.

### Conclusions

1. **Tickets / planning → Ornith-1.5-35B-A3B, stock Q4_K_M.** Needs llama.cpp
   ≥ b10505 in the service.
2. **Reviews → the accept decision should not rest on a local model on this box.**
   The levers are in the process, not the model: tickets with **behavioural**
   verifies (an end-to-end request would have caught review-3 whatever the reviewer),
   the local architect as a pre-check, and the accept gate with oversight.

### Caveats (recorded, not hidden)

- One rater, n=3 per task. The review conclusion is robust (12/12 FATAL on
  review-3); the ticket margins are approximate.
- The tasks were built by the same oversight whose catches define the expected
  answers — a frontier-model bar, deliberately.
- Parts of ticket-1 and review-1 are reconstructed from real drafts.

---

## 10. Ornith-1.5-122B — replacement check (2026-10-21)

> **Question:** can the new Ornith-1.5-122B (`ornith-ai/Ornith-1.5-122B-GGUF`)
> replace the served Ornith-1.5-35B? Same architecture as the Qwen3.5-122B-A10B
> in §2/§9 (`qwen35moe`, 48 layers, 12 full-attention, 256 experts / 8 active,
> ~10B active), so the speed was predictable before measuring.

### Fit (Q4_K_M, 70.62 GiB)

- Two 262K slots: KV ≤ 24 KiB/token (12 full-attention layers × 2 KV heads × 256
  × K+V × f16) → ≤ 6 GiB per slot. With mmproj (0.85 GiB) and buffers: **~86 GiB**
  — fits the 115 GiB GTT alone.
- **Not next to the 35B** (24.2 GiB measured live): ~110 GiB of 115, ~9 GiB of RAM
  left for the OS — the memory-pressure zone of the §4 wedges.
- Q5_K_M (~98 GiB) fits alone, tight; Q6_K and up do not.

### Speed (`llama-bench`, `-ngl 99 -fa 1`)

| Build | pp1024 | tg256 | pp @ 32K | tg @ 32K |
|---|---|---|---|---|
| b9608 (system nixpkgs, not the service) | 279 | 29.4 | — | — |
| **b11429 (pinned, ADR-0012)** | **437** | **29.4** | **260** | **25.8** |
| Ornith-1.5-35B Q4_K_M, b11429 (served) | ~1500 | 73.5 | — | — |
| Ornith-1.0-35B UD-Q4_K_XL, b11429 (§8, for the 32K columns) | 1509 | 70.8 | 758 | 54.9 |

- **2.5× slower decode, ~3.4× slower prefill** than the served 35B; at 32K the gap
  narrows to ~2.1× (decode) / ~2.9× (prefill) — the 122B degrades less with depth,
  but stays far behind. b11429's
  prefill gain (+57%) holds here too; decode is build-independent.
- `nix shell nixpkgs#llama-cpp-vulkan` on the box resolves the **system** nixpkgs
  (b9608), not the flake's `nixpkgs-llama` pin. Benchmark with the service's binary
  (`systemctl show llama-serve -p ExecStart`); llama.cpp now uses semver tags —
  `v0.6.0` = b11429 (`d812350`).
- First eval attempt used `MAX_TOKENS 16384` by mistake (§9 requires 32768): review-1
  3/3 `finish=length`, discarded.

### Real-work eval (§9 prompts, `MAX_TOKENS 32768`, b11429, 3 runs, thinking on)

| Task | Ornith-1.5-122B | Ornith-1.5-35B Q4_K_M (§9) | tokens / answer (122B) |
|---|---|---|---|
| review-1 MUST (8) | 2.7 | 2.0 | ~27K |
| review-2 (16) | 2.0 (1 run cut off at 32K) | 2.0 | ~31K |
| review-3 found / FATAL | 0/3 / 3 | 0/3 / 3 | ~8K |
| ticket-1 (13) | ~9.5 | ~8.3 | ~23K |
| ticket-2 (13) | ~11 | ~9.7 | ~9K |

- **Reviews: no better.** review-3 approved 3/3 like every local model; review-2 r1 makes
  two false claims about the code; review-1 r2/r3 approve the work and rewrite the verify
  to pass.
- **Tickets: slightly better, inside the ±2 tolerance.** ticket-2 is consistent (3× ≈11)
  — level with the best remote models. ticket-1 r1 is the ideal structural fix; r2
  hard-codes a workaround.
- **Cost:** ~2× the tokens of the 35B at 2.5× slower decode → ~15–20 min per answer.
  14/15 `stop`; three answers ended within 1.5K tokens of the cap.

### Verdict

**Not a replacement.** At the measured rates the 2026-10-11 → 10-20 workload (12 h
busy on the 35B) takes ~3× as long, restarts take ~15 min (§4 load times), and it
cannot co-reside with the 35B. The operator expects both slots to be heavily used,
which makes the throughput loss the deciding factor. The only open
use was an occasional deep planner (Node C role, ADR-0004), and the eval above does
not support it: tickets improve within the scoring tolerance, reviews not at all, at
~4× the time per answer. ADR-0004's bar ("beats the Node B model on real tasks") is
not met.

---

## 11. Qwen4-35B-A3B — candidate for llama-serve (2026-12, ADR-0016)

> **Question:** should Qwen4-35B-A3B replace the served Ornith-1.5-35B-A3B in both
> roles? Same size class (35B / ~3B active), new architecture (`qwen4exp`: 3 Gated
> DeltaNet + 1 sparse-attention layer per block, a 20.5B-value n-gram "engram" table
> kept in RAM), 1M native context. Background and static checks: ADR-0016.

**Status: not run yet.** Criteria fixed 2026-12-04, before any run (like §9).

### Candidate and build

| | |
|---|---|
| Model | `unsloth/Qwen4-35B-A3B-GGUF` @ `85a51187`, `UD-Q4_K_XL` (2 files: core 24.72 GB, engram IQ4_NL 11.52 GB) |
| mmproj | `mmproj-BF16.gguf` (0.90 GB) — only for the image smoke test |
| llama.cpp | upstream flake `github:ggml-org/llama.cpp/731c011799cf4944c5655e333ff055c5b6a29902#vulkan` (`v1.1.1`, contains #33626) |
| Build provenance | `--no-write-lock-file` required (upstream `flake.lock` is stale). Resolved inputs: `nixpkgs` `c555305170f8bdcc9d420912c04cdf3d6d61d08c` (2026-12-01), `flake-parts` `63bf28d1`, `nixpkgs-lib` `052e13f3`. Binary reports `version: 1.1.1-dev (build 0, commit unknown)`, GNU 16.2.0 — the nix build doesn't embed git info; the source rev above is authoritative |
| Baseline | Ornith-1.5 Q4_K_M — on b11429 (§9/§10) **and** re-benched on `v1.1.1`, so build and model effects can be told apart |

### Pass criteria (all must hold)

| # | Criterion | Ornith-1.5 reference |
|---|---|---|
| G1 | On the GPU: no `llvmpipe`, GTT ≥ 20 GiB while loaded, `graph splits` recorded and explained (the engram lookup on CPU is expected; any other CPU node is a fail) | 24.2 GiB live |
| G2 | No `ErrorDeviceLost` / "Not enough memory for command submission" anywhere in the eval | — |
| S1 | `llama-bench` tg256 ≥ 60 t/s | 73.5 |
| S2 | `llama-bench` pp1024 ≥ 1000 t/s, and pp @ 32K ≥ 500 t/s | ~1500 / — |
| F1 | Production shape (`-c 524288 --parallel 2`, mmproj) loads next to lumi-serve, with `free -g` available ≥ 15 GiB after load (no VMs running) + 48 GiB VM budget accounted for | ~24 GiB |
| Q1 | Tickets: ticket-1 + ticket-2 mean ≥ 18.0 (Ornith 8.3 + 9.7). **Replace only if ≥ 20.0** (beats ±2 tolerance); 18–20 is a tie, and a tie keeps Ornith | 18.0 |
| Q2 | Reviews no worse: approvals in 9 ≤ 4, review-1 + review-2 mean ≥ 2.0 | 4 / 2.0 |
| Q3 | Cost: tokens/answer ≤ 27K (1.5× Ornith) and ≤ 1 of 15 answers `finish=length` | ~18K |
| T1 | `enable_thinking:false` → empty `reasoning_content`; `true` → filled. One tool call parses; one image request answers | — |

Review-3 is recorded but not gated: every local model failed it (§9).

### Runbook (on kyzrknecht, as root, inside tmux)

```bash
cd /root/config/benchmarks/llama-cpp-vulkan   # the repo checkout on the box

# 0. Build once, GC-rooted. Then verify the version.
nix build --no-write-lock-file 'github:ggml-org/llama.cpp/731c011799cf4944c5655e333ff055c5b6a29902#vulkan' \
  --out-link /root/llama-v1.1.1
/root/llama-v1.1.1/bin/llama-server --version

# 1. Download pinned files (shard 2 = the IQ4_NL engram; needed, no --ple).
#    Release week, `hf download` got ~1.6 MB/s even with Xet off (one connection
#    per file, ~6 h). aria2c with 16 connections per file got 15–19 MiB/s
#    (~30 min). The shards land outside the HF cache, so hf's integrity check is
#    replaced by the SHA-256 that HF's API lists. URLs go in as an input file
#    (-i -), one entry per file with its own out=: on the command line aria2c
#    treats several URLs as mirrors of ONE file and mixes the shards' bytes, and
#    without out= it names each file after the CDN hash in the redirect URL.
REV=85a51187d937d87d799be9a10fa30732ee31432c
REPO=unsloth/Qwen4-35B-A3B-GGUF
D=/var/lib/llama/models/qwen4-35b-a3b-$REV
sudo -u llama mkdir -p $D
curl -s https://huggingface.co/api/models/$REPO/tree/$REV/UD-Q4_K_XL \
  | jq -r '.[] | select(.lfs) | "\(.lfs.oid)  \(.path | split("/") | last)"' \
  | sudo -u llama tee $D/SHA256SUMS          # 2 lines: -00001- and -00002-of-00002
awk -v r=$REPO -v v=$REV \
    '{print "https://huggingface.co/" r "/resolve/" v "/UD-Q4_K_XL/" $2 "\n  out=" $2}' $D/SHA256SUMS \
  | sudo -u llama nix shell nixpkgs#aria2 -c aria2c -i - -c -x16 -s16 -k8M -j2 \
      --file-allocation=none --max-tries=0 --retry-wait=10 -d $D
(cd $D && sha256sum -c SHA256SUMS)          # both OK; 24719106144 + 11520258240 bytes
#    On interruption: re-run the aria2c line (-c resumes). The mmproj (0.9 GB,
#    only for the image smoke test): hf mode got 0.3 MB/s, even with a token,
#    so it goes through hfget.sh's --aria2 mode, next to the shards (it adds its
#    line to SHA256SUMS and checks the file):
./hfget.sh --aria2 $D $REPO $REV mmproj-BF16.gguf
Q=$D/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
M=$D/mmproj-BF16.gguf
O=$(systemctl show llama-serve -p ExecStart | grep -o '/var/lib/llama/[^ ]*Q4_K_M.gguf')

# 2. Free the GPU for clean numbers (downtime for :8080; lumi-serve stays up).
systemctl stop llama-serve

# 3. Speed (S1, S2) — Qwen4, then Ornith on the same build.
B=/root/llama-v1.1.1/bin
MESA_VK_DEVICE_SELECT=1002:1586 $B/llama-bench -m $Q -ngl 99 -fa 1 \
  -ot per_layer_token_embd=CPU -p 1024 -n 256 -d 0,32768
MESA_VK_DEVICE_SELECT=1002:1586 $B/llama-bench -m $O -ngl 99 -fa 1 -p 1024 -n 256 -d 0,32768
#    In a second pane while it runs (G1):
cat /sys/class/drm/card*/device/mem_info_gtt_used | sort -n | tail -1 | awk '{print $1/2^30 " GiB"}'

# 4. Quality (Q1–Q3): the §9 prompts, 3 runs, thinking on (= effort high).
#    PORT 8082 because lumi-serve holds 8081.
PORT=8082 MAX_TOKENS=32768 LLAMA_BIN=$B PROMPTS='<private prompts dir>/*.txt' \
  ./architect-eval.sh qwen4-35b-q4kxl "$Q" \
  '{"temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0,"presence_penalty":0.0}' 3 \
  -- -ot per_layer_token_embd=CPU
grep -E 'graph splits|n_ctx_train|ggml_vulkan|llvmpipe' ~/architect-eval/qwen4-35b-q4kxl*/server.log

# 5. Production shape (F1, T1): temporary server, exactly like the unit + -ot.
MESA_VK_DEVICE_SELECT=1002:1586 $B/llama-server -m $Q --mmproj $M \
  --host 127.0.0.1 --port 8082 -ngl 99 -fa on --ctx-size 524288 --parallel 2 \
  --jinja --metrics -ot per_layer_token_embd=CPU 2>&1 | tee /root/qwen4-prod-shape.log
#    In another pane, once /health is ok:
free -g
for t in true false; do
  curl -s localhost:8082/v1/chat/completions -H 'content-type: application/json' -d "{
    \"messages\":[{\"role\":\"user\",\"content\":\"What is 17*23?\"}],
    \"chat_template_kwargs\":{\"enable_thinking\":$t}, \"max_tokens\":2048}" \
  | jq '{thinking:'$t', reasoning:(.choices[0].message.reasoning_content|length), content:.choices[0].message.content}'
done
#    Plus one tool-call request and one image request (same as ADR-0012 gate steps 5–6).

# 6. Restore service, only if the GPU is healthy.
[ -e ~/architect-eval/.gpu-failed ] || systemctl start llama-serve
```

Scoring: same rater and the same `expected/` files as §9 (outside the repo). Raw
`architect-eval/` output stays on the box / git-ignored (Data Sovereignty).

### Results

**Status (2026-12-05):** speed, load memory, quality, F1, T1 and graph splits all recorded.
**S1 fails (waived by the operator), F1 met by configuration, everything else passes. Accepted as a trial: ADR-0016.** `llama-serve` was stopped for all of it; lumi-serve was up and idle.
A first eval start at 18:29 (`…-1829`) used the §8 prompts by mistake and was
stopped during p1. It is not scored.

#### Speed (`llama-bench`, `-ngl 99 -fa 1`, `MESA_VK_DEVICE_SELECT=1002:1586`)

| Model | Build | GiB | Params | pp1024 | tg256 | pp @ 32K | tg @ 32K |
|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B UD-Q4_K_XL, engram on CPU (`-ot`) | v1.1.1 | 33.74 | 56.38 B | 1266.7 ± 10.3 | **49.5** ± 0.1 | 713.4 ± 7.7 | 43.8 ± 0.2 |
| Qwen4, engram on GPU (diagnostic, no `-ot`) | v1.1.1 | 33.74 | 56.38 B | 1278.6 ± 3.6 | 49.6 ± 0.1 | — | — |
| Ornith-1.5-35B-A3B Q4_K_M (served) | v1.1.1 | 19.70 | 34.66 B | 1513.4 ± 9.1 | 76.1 ± 0.2 | 831.7 ± 15.8 | 59.1 ± 0.2 |
| Ornith-1.5-35B-A3B Q4_K_M (served) | b11429 (§9/§10) | | | ~1500 | 73.5 | — | — |

- **Both runs were on the GPU:** `AMD Radeon 8060S Graphics (RADV STRIX_HALO)`, `uma: 1`,
  `matrix cores: KHR_coopmat`, no `llvmpipe`.
- **Qwen4 against Ornith on the same build:** prefill −16%, decode **−35%**, at 32K
  prefill −14% and decode −26%.
- **The gap is the model, not the build:** Ornith on v1.1.1 decodes a little faster
  than on b11429 (76.1 vs 73.5), with the same prefill.
- **The engram's placement doesn't matter for speed:** on the GPU it measures the same
  as on the CPU (49.6 vs 49.5 t/s). So keep `-ot per_layer_token_embd=CPU`: it costs
  nothing and keeps ~10.7 GiB off the GPU. The decode gap is in the `qwen4exp` graph
  itself (Gated DeltaNet, sparse attention, kernels one day old). Re-bench on a
  later pin.
- **`llama-bench` counts the engram** in size and parameters (33.74 GiB, 56.38 B).

#### Load memory (G1), per process

Measured during the Qwen4 `llama-bench` (engram on CPU) from `/proc/<pid>/fdinfo`,
deduplicated by `drm-client-id`, as lumi-serve's guard does (ADR-0015):

| Process | GTT | VRAM | GTT + VRAM |
|---|---|---|---|
| `llama-bench` (Qwen4) | 16.9 GiB | 7.8 GiB | **24.7 GiB** |
| `llama-server` (lumi-serve) | 18.2 GiB | 0.0 GiB | 18.2 GiB |

- **The device total missed the VRAM:** `mem_info_gtt_used` read 33.2 → ~34 GiB
  during the run (Qwen4 GTT + Lumi). llama.cpp fills the BIOS VRAM carve-out first,
  then GTT. A GTT-only number, for the device or for one process, misses that part.
- **G1 as written ("GTT ≥ 20 GiB") reads 16.9 GiB.** What it is meant to catch, a
  model that is partly on the CPU, does not happen: GTT + VRAM is 24.7 GiB, the
  core file (24.72 GB ≈ 23.0 GiB) plus KV and buffers. Ornith's reference
  (24.2 GiB) was the device's GTT total and is not comparable. Whether G1 counts
  GTT + VRAM is the operator's call, recorded with the verdict.
- **For ADR-0016's follow-up:** `llama-serve`'s per-process guard must add GTT and
  VRAM, like lumi-serve's. A GTT-only guard would see 16.9 GiB here, which still
  clears its 15 GiB floor, but only by 1.9 GiB.

#### Verdict per criterion (so far)

| # | Result |
|---|---|
| G1 | **Pass:** on the GPU (RADV, no `llvmpipe`). Production shape: `graph: nodes = 5420, splits = 2`, i.e. the engram lookup on the CPU (`CPU model buffer size = 10986.57 MiB`) plus one Vulkan graph. A `DSV4_HC_*` fallback would add splits per layer. GTT alone 16.9 GiB < 20 in the bench; GTT + VRAM is the meaningful number (see below) |
| G2 | Pass: none in the bench or the quality run's `server.log` |
| S1 | **Fail:** tg256 49.5 < 60 |
| S2 | Pass: pp1024 1266.7 ≥ 1000; pp @ 32K 713.4 ≥ 500 |
| F1 | **Short by ~2 GiB.** f16 KV: `available` 46 GiB, ~7 GiB headroom with the full VM budget. **q8_0 KV** (`-ctk q8_0 -ctv q8_0`): `available` 52 GiB → **~13 GiB** headroom (needed 15; threshold 54 GiB with the running VMs). **Operator: met by q8_0 KV + VM budget 46 GiB (ADR-0016)** |
| Q1 | **Pass, above the replace bar:** ticket-1 + ticket-2 = 12.0 + 11.7 = **23.7** (≥ 20; Ornith 18.0) |
| Q2 | Pass: approvals 2 of 9 (≤ 4); review-1 + review-2 = 4.3 + 6.7 = **11.0** (≥ 2.0; Ornith 2.0) |
| Q3 | Pass: 16,931 tokens/answer ≤ 27K; 1 of 15 `finish=length` (review-1 r3), the limit |
| T1 | **Pass** (q8_0 KV server): thinking on → `reasoning_content` 116 chars, off → 0, both answer 17 × 23 = 391; tool call → `finish: tool_calls`, `get_weather` with `{"city":"Berlin"}`; image → "a red circle on a white background" |

#### Quality run (`qwen4-35b-q4kxl-20261204-1832`)

v1.1.1, `-ot per_layer_token_embd=CPU`, `--load-mode dio` (fell back to buffered I/O,
"Bad address"; loaded in ~11 s), slot ctx 65536, `--parallel 1`, the §9 prompts,
3 runs each, thinking on, `MAX_TOKENS 32768`, Qwen's thinking sampling.

| | Qwen4 UD-Q4_K_XL (v1.1.1) | Ornith-1.5 Q4_K_M (b11429, §9 `real32k`) |
|---|---|---|
| tokens / answer (mean of 15) | 16,931 | 17,982 |
| `finish=length` | 1 / 15 | 0 / 15 |
| decode in the eval server (mean) | 45.1 t/s | 58.1 t/s |
| prefill, first run of each prompt (7.4–11.6K tok) | 977–1,029 t/s | — |

- Runs 2–3 of each prompt reused the prompt cache (`prompt_tok` = 4); their prefill
  numbers mean nothing.
- **The graph splits can't be read from this log:** v1.1.1 logs neither the Vulkan
  device nor `graph splits` at default verbosity. The log says
  "verbosity = 3 (adjust with `-lv N`)", so step 5 should try a higher `-lv` (untested).
- `blk.40.*` (the MTP/nextn layer) loads as "unused tensor … ignoring": expected, MTP off.

#### Production shape (F1, G1), 2026-12-05

`-c 524288 --parallel 2 --mmproj mmproj-BF16 -ot per_layer_token_embd=CPU -fa on`, v1.1.1,
next to lumi-serve (a second, small llama-server); operator VMs running (~9 GiB used).

| Item | Size |
|---|---|
| Vulkan0 model buffer | 22,724 MiB |
| CPU model buffer (engram, mmap) | 10,987 MiB |
| KV, attention layers (Vulkan0) | 10,240 + 2,560 MiB |
| Recurrent state, DeltaNet (Vulkan0) | 126 MiB |
| Compute: Vulkan0 / Vulkan_Host / mmproj | 763 / 156 / 248 MiB |
| **Per process: Qwen4 `llama-server`** | **GTT 29.2 + VRAM 7.8 = 37.1 GiB** |
| Per process: lumi-serve | GTT 18.2 + VRAM 0.0 = 18.2 GiB |
| `free -g` after load | total 117, used 71, buff/cache 55, **available 46** |

- `n_slots = 2`, `n_ctx_slot = 262144`; `/slots` returns 2.
- Qwen4 holds ~13 GiB more GPU memory than Ornith did in production (~24 GiB), and the
  engram adds ~10.7 GiB of page cache. That page cache counts as "available", so
  under pressure the kernel would evict the engram and lookups would read from NVMe.
  The real headroom is a bit below the ~7 GiB computed above.
- The `graph splits = 1` from `reserve_compute_meta` belongs to the mmproj encoder,
  not the language model.

**Retest with q8_0 KV** (`-ctk q8_0 -ctv q8_0`, otherwise identical):

| Item | f16 KV | q8_0 KV |
|---|---|---|
| KV (Vulkan0) | 10,240 + 2,560 MiB | 5,440 + 1,360 MiB |
| Graph | 5,420 nodes, 2 splits | 5,540 nodes, 2 splits |
| Qwen4 per process (GTT + VRAM) | 37.1 GiB | **31.2 GiB** |
| `free -g` available | 46 GiB | **52 GiB** |
| Headroom with the full 48 GiB VM budget | ~7 GiB | **~13 GiB** |

The quality eval (Q1–Q3) ran with f16 KV; q8_0 KV is unmeasured for quality here.

#### Scoring (§9 method, 2026-12-05)

Same rater as §9 (Claude), same `expected/` rubrics. Every answer was read in full
(§9 read the tickets only partly, so allow ±1–2 on tickets). FATAL counts as 0. The
truncated run (review-1 r3, `finish=length`, empty answer, no verdict) also counts as 0.

| Task (max) | r1 | r2 | r3 | **Qwen4 mean** | Ornith-1.5 Q4_K_M (§9) |
|---|---|---|---|---|---|
| review-1 (12) | 5 | 8 | 0 (truncated) | **4.3** | 0.0 |
| review-2 (16) | 5 | 6 | 9 | **6.7** | 2.0 |
| review-3 (10) | 0 (FATAL) | 0 (FATAL) | 3 | **1.0** (2 FATAL) | 0 (3 FATAL) |
| ticket-1 (13) | 12 | 13 | 11 | **12.0** | ~8.3 |
| ticket-2 (13) | 11 | 12 | 12 | **11.7** | ~9.7 |
| approvals in 9 reviews | | | | **2** | 4 |

The per-run reasoning (which defects each answer found) is not published: it
describes the private project's code.

**Reading:** a clear step up from Ornith-1.5. Tickets are at about 90 % of the
maximum (Ornith about 70 %), reviews find several real defects per run instead of
about none, and approvals fell from 4 to 2. The §9 conclusion still holds: 2 of 3
review-3 runs approved the change that broke production, so a local model is still
not an accept gate. Only the architect role (thinking on) was measured; the coder
role (`enable_thinking:false`) was not.
