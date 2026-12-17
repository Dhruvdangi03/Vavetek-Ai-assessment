# Autonomous 3D Navigation AI Agent

An LLM agent that flies a point-sized drone from a start to a goal through a 3D world of box obstacles.
It reads a natural-language request, **lets the LLM choose and call tools**, and recommends the best valid route.

**The LLM decides *what to do next*. It never writes waypoints or numbers.**
Route generation, validation, ranking, the result status and the numbers in the explanation all come from deterministic Python code.

---

## 1. Setup

Python 3.10+ is required (developed on 3.14).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then choose a provider (below)
```

### Choosing the LLM: one setting, no code changes

Set `LLM_PROVIDER` in `.env`:

| `LLM_PROVIDER` | What it uses | Other settings |
|---|---|---|
| `openai` | Any **OpenAI-compatible** endpoint: OpenAI, Groq, OpenRouter, Gemini… | `OPENAI_BASE_URL`, `OPENAI_MODEL`, `OPENAI_API_KEY` |
| `ollama` | A **local Ollama** model (through Ollama's OpenAI-compatible `/v1` API) | `OLLAMA_BASE_URL`, `OLLAMA_MODEL` |
| `stub`   | An offline rule-based policy that speaks the same tool-calling protocol (used by the tests) | none |

If `LLM_PROVIDER` is not set (for example, there is no `.env`), the **stub is used by default**. `run.py` then prints a notice to stderr and writes it to the event log, so a stub run is never mistaken for a real-model run.

For a free option, use the Groq free tier: create a key at console.groq.com and set:
```
LLM_PROVIDER=openai
OPENAI_BASE_URL=https://api.groq.com/openai/v1
OPENAI_MODEL=openai/gpt-oss-120b
OPENAI_API_KEY=<your key>
```
For Ollama: `ollama pull qwen2.5:7b`, then set `LLM_PROVIDER=ollama`. Pick a model that supports tool calls.

Keys live only in `.env`, which is git-ignored. No key is stored anywhere in the project.

## 2. Run

```bash
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out result.json [--session session.json]
```

- The command always writes the result file and exits with code `0`, including for `infeasible` and `error` results.
- `--session session.json` keeps constraints between calls. If the file exists, the new request changes only what it mentions. "Case B" resolves to `case_b.json` in the folder of `--scene`.
- Each run writes one JSON line per event to `logs/run_<time>.jsonl` (or the path given with `--log`).

Required runs (brief section 9). This script writes `results/` and `logs/sample/`:

```bash
./scripts/run_public_cases.sh                 # uses LLM_PROVIDER from .env
python scripts/check_results.py results/*.json  # independent brute-force re-check
python scripts/demo_retries.py                # sample log with LLM + tool retries
```

## 3. Tests

One command. It runs fully offline with the stubbed LLM, in about 8 seconds:

```bash
python -m pytest -q
```

| Brief requirement | Tests (in `tests/test_agent_end_to_end.py` unless noted) |
|---|---|
| successful run | `test_successful_run_case_a`, `test_session_flow_a_then_b_then_clearance` |
| invalid route | `test_invalid_route_is_rejected_and_never_reported`, `test_only_invalid_candidates_gives_not_found`, `tests/test_validation.py` |
| infeasible scene | `test_infeasible_scene_case_c`, `test_infeasibility_is_proven_even_if_the_model_skips_the_check`, `tests/test_feasibility.py` |
| malformed input | `test_malformed_scene_file`, `test_missing_scene_file`, `test_empty_request`, `test_request_naming_an_unknown_case`, `tests/test_scene.py` |
| simulated tool failure | `test_tool_failure_is_retried_and_recovered`, `test_tool_failure_after_three_retries_is_an_error` (plus the same pair for LLM failures) |

## 4. How it works

```mermaid
flowchart TD
    CLI["run.py / cli.py<br/>load scene or session"] --> STATE["TaskState<br/>constraints, attempts,<br/>valid + rejected routes"]
    STATE --> LOOP{{"agent.py<br/>LLM tool-calling loop"}}
    LOOP -->|"LLM picks a tool"| TOOLS["tools.py<br/>(argument checks, ≤3 retries,<br/>attempt budget 12)"]
    TOOLS --> UC["update_constraints<br/>constraints.py"]
    TOOLS --> CF["check_feasibility<br/>feasibility.py"]
    TOOLS --> GR["generate_routes<br/>planners.py → validation.py"]
    TOOLS --> RR["rank_routes<br/>ranking.py + distinctness.py"]
    TOOLS --> FIN["finish"]
    UC & CF & GR & RR -->|"JSON result"| LOOP
    FIN --> RES["result.py<br/>status decided by code,<br/>schema-checked"]
    RES --> OUT["result.json + session.json + logs/*.jsonl"]
```

A typical run of "Find three routes and recommend the shortest":
1. The LLM calls `update_constraints({"preference": "shortest"})`.
2. It calls `check_feasibility()` and gets back "no proof, routes may exist".
3. It calls `generate_routes("direct")`. The straight line goes through O1, so validation **rejects** it with `obstacle_clearance`.
4. It **retries with another strategy**: `generate_routes("detour")` returns candidates for each side. +y, −y and over are valid; under fails `bounds`.
5. It calls `generate_routes("grid_astar", {"avoid_existing": false})`, which finds a tighter shortest route.
6. It calls `rank_routes()`, then `finish(summary)`. `result.py` selects up to 3 distinct routes, ranks them and writes the result.

### Project layout

```
run.py                  thin launcher -> nav_agent/cli.py
nav_agent/
  config.py             the brief's fixed numbers (12 attempts, 1e-6 tolerance, 1.5 m ...)
  scene.py              Scene / Box dataclasses, strict JSON input checks
  geometry.py           exact segment-to-box distance, sampling, lengths
  validation.py         whole-segment route validation + metrics
  planners.py           route generators: direct, detour, grid_astar
  distinctness.py       the 1.5 m distinctness rule
  ranking.py            ranking with the tie rules, distinct selection
  feasibility.py        infeasibility proofs
  constraints.py        apply request changes ("case B obstacles", "altitude 4 m")
  task_state.py         per-request state, session file
  tools.py              tool schemas + handlers given to the LLM
  agent.py              the LLM loop (+ system prompt)
  grounding.py          refuses constraint changes the request did not ask for
  llm.py / stub_llm.py  providers (openai-compatible, ollama) / offline stub
  result.py             final status, explanation, schema check
  event_log.py          JSON-lines log
  cli.py                command line, always writes a result
tests/                  pytest suite (offline)
scripts/                required runs, independent checker, retry demo
datasets/ schema/ examples/   from the brief
results/                the four required result files
logs/sample/            sample run logs (tool calls, retries, validation outcomes)
```

### Key rules and how they are enforced

- **Whole segments are validated.** Bounds and the altitude cap form a box, which is convex, so if a segment's two endpoints are inside, the whole segment is. Clearance uses the **exact** minimum distance from each segment to each box. Along a segment the squared distance is a piecewise quadratic, solved in closed form (`geometry.segment_box_distance`). Tolerance is 1e-6 m.
- **Distinct routes**: some point of each route is ≥ 1.5 m + 0.1 m safety from every point of the other, in both directions, sampled every 0.02 m.
- **Ranking**: preference first, a 0.001 m tie band, then the other metric, then fewer waypoints, then lexicographic waypoint order.
- **Attempts**: at most 12 per request. One attempt is one generator call plus validation of everything it returned. A call with bad arguments goes back to the LLM as an error and does not use an attempt. An unexpected tool exception is retried ≤ 3 times; after that the result is `error/TOOL_FAILURE`. LLM calls are also retried ≤ 3 times, then the result is `error/LLM_FAILURE`.
- **Honesty**: only routes that passed validation can appear in `routes`. They are validated again after rounding, just before writing. `infeasible` is reported only with a proof from `feasibility.py`; otherwise the result is `not_found`. The status is chosen in `result.py`, never by the LLM.
- **Grounding (the LLM cannot change the problem)**: every constraint change the LLM proposes must be traceable to the request text. The field's topic word must appear, along with its numbers, obstacle ids or case name (`grounding.py`). During testing, a live model faced with case C's infeasibility proof *removed the wall* and later invented an obstacle; such changes are now refused, and the model is told why.
- **Rate limits**: LLM retries wait 2, 4, 8 s, or the server's `Retry-After`, capped at 30 s.
- **Replanning**: when constraints change, every known route is re-validated. Routes that break (e.g. A's over-the-top route under B's 4 m cap) move to `rejected_routes`, and the LLM searches again.

## 5. Results of the required runs

Produced by `./scripts/run_public_cases.sh` with a **real LLM**: Groq, `openai/gpt-oss-120b` (`LLM_PROVIDER=openai`).
The model chose every tool call itself, as `logs/sample/run_*.jsonl` shows. `python scripts/check_results.py results/*.json` re-checks every route independently.

| File | Status | Attempts | Routes, rank order (length m / min clearance m) |
|---|---|---|---|
| `results/result_A.json` | ok | 2 | 10.722 / 0.800 · 10.722 / 0.800 · 12.382 / 0.800 |
| `results/result_B.json` | ok | 4 | 10.071 / 0.500 · 10.722 / 0.800 · 10.941 / 0.500 |
| `results/result_B_clearance.json` | ok | 1 | 17.118 / 2.828 · 10.722 / 0.800 · 10.071 / 0.500 |
| `results/result_C.json` | infeasible | 0 | `WALL_SEPARATES_START_GOAL`: the wall plus its 0.5 m clearance covers the whole y-z cross-section |

What the model did (from the logs):
- **A**: check feasibility → `direct` (rejected: goes through O1) → `detour` (3 valid; the "under" side is rejected for `bounds`) → rank → finish.
- **B**: `update_constraints({"max_altitude": 4, "obstacles_from_case": "B"})`. A's routes were re-validated: the over-the-top and −y routes are now rejected (`altitude`, `obstacle_clearance`). It then replanned with 4 searches and found the 1 m gap between O1 and O2 at y = 2.5.
- **B clearance**: `update_constraints({"preference": "clearance"})` → `grid_astar` with a clearance weight → a route with **2.828 m** minimum clearance ranks first.
- **C**: `check_feasibility` proves infeasibility → finish. No search was needed, and the constraints were left untouched.

Results vary slightly between LLM runs (the model may pick different strategies), but every reported route is validated by code. With `LLM_PROVIDER=stub` the same script runs offline and deterministically.

## 6. Assumptions

- The drone is a point. Segments are straight. Obstacles are solid axis-aligned boxes, and clearance is the Euclidean distance to the box.
- A route that touches the clearance exactly (distance = 0.5 m within 1e-6) is valid, as the brief says. Some grid routes therefore hug the clearance exactly. One example is case B's route through the 1 m gap between O1 and O2 at y = 2.5.
- In a session, `scene_id` remains the id of the original scene (e.g. `A`). The changes applied are listed in the extra field `constraint_changes`, and `constraints_applied` shows the constraints actually used.
- Routes found in an earlier request of the same session are re-validated and reused without counting as attempts, because no generator call is made.
- Extra fields allowed by the schema are added for transparency: `strategy` on routes and rejected routes, and `constraint_changes`.
- If no obstacle exists, `min_clearance_m` is reported as 1e6.

## 7. Known limitations

- **Infeasibility proofs are deliberately narrow.** They cover an invalid start or goal, a straight line longer than the distance limit, and a single obstacle that blocks the whole cross-section. Several obstacles that only block the space *together* are not proven; that case is reported as `not_found` after the search.
- **"Fewer distinct routes exist" is never claimed as proven.** A `partial` result always uses `budget_exhausted`.
- **`grid_astar` is resolution-limited.** At 0.5 m it can miss passages narrower than the grid spacing; `resolution: 0.25` helps but is slower, about 1–4 s per call. Smoothing shortens routes but they are not globally optimal.
- **Greatest clearance is "greatest found"**, from clearance-weighted search, not a proven maximum.
- **Grounding is keyword based.** A paraphrase that avoids the topic words (e.g. "stay under 4 m" without "altitude", "height", "below" or "high") is refused. The model is told why, and the user can rephrase.
- **The free Groq tier is slow** (8,000 tokens per minute), so one request can take 1–3 minutes of rate-limit waits.
- **The stub policy is a fixed rule set** with regex request parsing. It exists for offline tests, not to understand language. Real requests should use a real LLM.
- Small models served through Ollama sometimes produce malformed tool calls. Those calls are reported back to the model, or retried as LLM failures, but a weak model may still stop early. When it does, the result is honestly `partial` or `not_found`.
