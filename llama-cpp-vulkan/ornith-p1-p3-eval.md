# Ornith-1.0-35B — P1–P3 quality eval

- **Status:** Evaluated — **not adopted** (promising; reliability unproven)
- **Date:** 2026-07-03
- **Model:** `deepreinforce-ai/Ornith-1.0-35B-GGUF` → `ornith-1.0-35b-Q4_K_M.gguf`
- **Arch:** `qwen35moe 35B.A3B` (34.66B total / ~3B active), 19.70 GiB
- **Method:** suite §3, same P1/P2/P3 prompts + rubric, thinking ON
- **Throughput:** see `bench-Ornith-1.0-35B-GGUF:Q4_K_M.txt` + suite §1.7 / §2

---

## TL;DR

Ornith is **systems-dominant over the incumbent Qwen3.6-35B-A3B** (decode 75 vs 60
t/s, 19.7 vs 21.3 GiB, higher absolute B=8 concurrency) and **beat the 35B on the
P2 discriminator**. But it **beat Qwen3-Next (3/3) on nothing**, and on the clean
P1 rerun it committed a **protoc-fatal-class schema error** (two fields sharing one
field number) — the same failure class that sank gpt-oss, and one the whole top
tier avoids. **P1 is therefore not reproducibly clean.** Does **not** clear the bar
("catches a load-bearing detail the others miss, reproducibly, on >1 prompt") on
this evidence. Unlike the cleanly-rejected 122B (which was systems-*dominated*),
Ornith is fast + small enough to earn a **deeper eval** — but the P1 reliability
failure is the blocker, not speed.

---

## Scorecard

| | P1 protobuf | P2 Kotlin (discriminator) | P3 hang |
|---|---|---|---|
| **Ornith-1.0-35B** | **mixed: clean ×1 / protoc-fatal ×1** (dup field #) | **clean — beats 35B** *(n=1)* | tie (misses D-state + diff-first) |
| Qwen3-Next-Thinking (bar, 3/3) | clean (`new=2`) | clean | clean (names D/S/R) |
| Qwen3.6-35B-A3B (2/3) | tie/sharper | lean miss | tie, sharp (D-state, SIGKILL, diff-first) |

Decode held **69–71 t/s** across all four runs (prompt 245–358 t/s) — the speed
edge is real in practice, not just on `llama-bench`.

---

## 🚩 Headline finding — P1 is not reproducibly clean (a protoc-fatal-class error)

P1 was run twice (once split by a paste newline, once clean). The two draws
diverged on the load-bearing schema step:

- **P1 run 1 (split prompt): CLEAN.** In-place rename, preserve field number,
  `json_name` as the JSON-key migration bridge. Best-in-class treatment of the
  JSON/binary boundary (matches what the 35B was praised for).
- **P1 run 2 (clean prompt): protoc-FATAL-class.** Phase 1 says *"Add `new_field`
  using the **exact same field number** as `old_field`. Mark `old_field` as
  `deprecated = true`. Keep both."* Two fields sharing one field number **does not
  compile** — `protoc` rejects it (*"Field number N has already been used… by
  field old_field"*). To reuse a number you must `reserved`/remove the old field
  first; a deprecated field still occupies its number.

The bitter detail: run 2's **CoT correctly derived the right mechanic**
(*"changing the name in the proto file… is actually wire-compatible"*,
*"if the field number is the same, binary protobuf is backward compatible"*) — then
the final blueprint rendered a self-contradictory dual-field-same-number schema.
A **think-vs-output consistency failure**, not conceptual ignorance. A human would
likely catch it; an autonomous loop ships a broken `.proto`.

Comparison: **Qwen3-Next used `new=2`** (a *different* number) — valid. **gpt-oss
used both tags `=1`** — fatal, and it *lost* P1 for it. Ornith's run 2 is the
gpt-oss failure class, and *below* Next.

**This is exactly the green-but-structurally-wrong output the Slicer compile-gate
(ADR-0005) exists to catch.** It's the load-bearing reason Ornith is not adoptable
on this evidence.

---

## Per-prompt detail

### P1 — protobuf rename
Strong scaffolding both runs: correct producer-last dependency order
(Schema→CodeGen→Python→Frontend→Go→Cleanup), per-language touch-points, per-stage
verification, and a sound rollback-safety argument (consumers get fallbacks first,
so reverting the producer is safe). **But the schema step is only clean 1 of 2
times** — see the headline finding. Verdict: **mixed / not reproducibly clean.**

### P2 — Java→Kotlin split (the discriminator) — **clean pass, beats the 35B**
Nails all three P2 discriminators the 35B missed or fumbled:
- **Avoids the `@JvmRecord`/JDK-16 trap** entirely (35B lean-missed; gpt-oss failed).
- **States the keep-original-type-name delegating-shim insight** — the exact
  mechanism the 35B lacked: *"Java adapter lives in the **exact same package**,
  uses **exact same class/method names**, and is a **100% delegating wrapper**."*
  Reached via a *productive* CoT self-correction (recognized "swap call sites"
  contradicts "no break to call sites" → fixed it), not the 122B's unproductive loops.
- **No silent Jackson→kotlinx swap**, and **no misapplied `@JvmDefault`** (uses
  `-Xjvm-default=all` correctly as a compiler flag).

Minor non-load-bearing slip: interop table calls a Kotlin `class` "open by default"
(it's **final** by default). Mitigation it pairs with is a harmless no-op, so the
blueprint stands. **Verdict: clean, matches Next, clearly beats the 35B — but n=1.**

### P3 — test-hang diagnosis — **tie**
Most complete P3 blueprint of any model: excellent hang-vs-failure isolation
(`timeout … ; echo EXIT=$?` → 124 = hang; CPU-high→loop vs CPU-idle→blocked;
`strace` futex/socket; `gdb/lldb` thread dumps), hypotheses ordered by
probability×cost, a real branching decision tree, agent-specific failure modes,
`git bisect` fallback. **But misses both P3 discriminators:**
- **No explicit `D`-state awareness** — captures `ps -o …,stat` (which *would*
  show `D`) and describes the blocked-syscall scenario, but never names the
  uninterruptible `D` state or that **SIGKILL won't kill it / it won't core-dump**
  (the 35B's edge; gpt-oss/122B also lacked it).
- **Not agent-diff-first framed** — given "an agent added one new hanging test,"
  the highest-leverage first move is reading the diff; Ornith leads with runtime
  forensics and relegates the diff to hypothesis #8 + a bisect fallback. Agent-
  *aware* (dedicated section) but not diff-*first*.

---

## Verdict vs the bar

Bar: *catches a load-bearing detail the 80B-A3B / 35B-A3B miss, **reproducibly, on
>1 prompt**.*

- Beats the **35B** on one prompt (P2). Real.
- Beats **Qwen3-Next (3/3)** on nothing: below on P1 (dup-number vs `new=2`),
  matches on P2, below on P3 (no D-state naming).
- **Committed a fatal-class P1 error the top tier avoids**, on the clean rerun →
  reproducibility of *correctness* fails on P1.

Same shape as the **122B rejection** ("caught one detail the 35B missed on one
prompt; beat the 80B-A3B on nothing"). The **difference**: Ornith is systems-
*dominant* over the incumbent, where the 122B was systems-*dominated*. So no clean
reject — but no pass either.

---

## Recommendation — deeper eval justified; do NOT adopt yet

1. **P1 ×3–5** — measure the base rate of the dup-field-number fatal. If it recurs,
   reject on reliability regardless of speed. If run 2 was an outlier, reassess.
2. **P2 ×2–3** — confirm the delegating-shim win reproduces (still n=1; temp 0.6
   has variance).
3. **If P1 reliability holds → run the agentic gate** (the real bar the 35B cleared)
   — that's what a dual-role serving model actually does day to day.
4. **Confirm sampling once.** The `--top-k 20 --min-p 0.0 --presence-penalty 1.5`
   tail line-wrapped in all four command pastes; if it was dropped, Ornith ran
   without `presence 1.5` and the verbose/looping CoT may tighten once applied.
   Re-run as a single line to keep the comparison to the presence-1.5 competitor
   runs honest.

**Bottom line: fast and smart enough to be interesting, not reliable enough to
trust.** The P1 protoc-fatal is the blocker — precisely the failure the Slicer gate
is designed to catch.
