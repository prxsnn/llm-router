# LLM cost router

Companies overpay for language models by sending every request to the most expensive one. This
gateway sends each request to a cheap model first when that makes sense, checks the cheap answer,
and pays for the strong model only when it is likely to be worth its price.

**Result on models of 2025:** the router matched **GPT-5's average quality at about a quarter of its
cost**. Over ten random splits of 11,263 questions it kept 100.3% of GPT-5's quality (lowest split 97.7%,
highest 102.8%) at 24% of the cost. Spending the same money on GPT-5 at random keeps 95.7%. "On average"
matters here: GPT-5 stays better on code and expert questions. Sending code straight to GPT-5 closes that gap, for 29% of the
cost instead of 24% ([details](#models-of-2025)).

![Cost against quality on models of 2025](results/figures/models_of_2025.png)

## How it works

```mermaid
flowchart LR
    A[Request] --> B{Cache, budget}
    B -->|new| C{Decision 1:<br/>read the prompt}
    C -->|worth it already| S[Strong model]
    C -->|not worth it| K[Return cheap answer]
    C -->|unsure| D[Cheap model + second cheap model]
    D --> E{Decision 2:<br/>check the answer}
    E -->|good enough| K
    E -->|strong model is worth its price| S
    S --> R[Return strong answer]
```

Both decisions estimate the same thing: **how much quality the strong model would add, per dollar it
would cost**. Decision 2 also sees the cheap reply and whether a second cheap model gives the same
final answer. Each decision is a small LightGBM model reading 10 and 16 simple numbers. The strong model's
bill is predicted too, because nobody knows it before the call.

The dashboard replays recorded answers of GPT-5, Qwen3 and DeepSeek through the same code, so anyone can move the
spending slider and watch the decision without an API key:

![The demo page](results/figures/demo.png)

Apps that already use the chat-completions API change only the address:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="your gateway key")
client.chat.completions.create(model="auto-0.25", messages=[{"role": "user", "content": "Hi"}])
```

`auto-0.25` asks for about 25% of the strong model's cost. Plans from 0.1 to 0.7 are available when the strong
model costs much more than the cheap one. With a small price gap only the higher plans are possible.

## Results

Every number comes from the files in [`results/`](results).

### Models of 2025

GPT-5 is the strong model, Qwen3-235B the cheap one (40 times cheaper), and DeepSeek-V3.1 gives the second
opinion. The pair, the features and the plan were chosen on training and validation questions. The numbers are
averages of ten random splits, because the first split turned out to be a lucky one (103.3% at 23.6%).

| Planned cost | Actual cost | Quality kept (lowest to highest split) | Question only, same cost | Random mix, same cost |
| ---: | ---: | ---: | ---: | ---: |
| 10% | 9.2% | 97.2% (94.0 to 100.0) | 95.7% | 94.8% |
| **25%** | **24.3%** | **100.3% (97.7 to 102.8)** | **98.1%** | **95.7%** |
| 40% | 39.3% | 102.4% (100.7 to 104.4) | 99.8% | 96.5% |
| 50% | 48.9% | 103.2% (101.5 to 104.9) | 100.7% | 97.1% |
| 70% | 68.4% | 104.6% (103.3 to 106.8) | 102.4% | 98.2% |

More than 100% is possible because Qwen3 knows some facts that GPT-5 does not. Qwen3 alone keeps 94.4%.

**What the average hides.** Share of right answers with the 25% plan:

![By benchmark](results/figures/by_benchmark_2025.png)

| Benchmark | Questions | Qwen3 alone | Router | GPT-5 alone |
| --- | ---: | ---: | ---: | ---: |
| SimpleQA, short facts | 4,291 | 54.7% | 57.1% | 47.7% |
| MMLU-Pro, exams | 2,946 | 83.4% | 87.4% | 87.5% |
| Humanity's Last Exam | 1,977 | 9.9% | 11.8% | 26.3% |
| LiveCodeBench, code | 959 | 69.9% | 80.1% | 89.1% |
| Arena-Hard, open requests (judge's score) | 720 | 73.3% | 73.2% | 70.5% |
| GPQA, science | 198 | 56.4% | 79.3% | 87.0% |

**The gap on code can be closed.** With the setting `ALWAYS_STRONG=code`, the gateway recognises programming tasks from their words
and sends them straight to GPT-5. Averages of the same ten splits:

| Setting | Cost | Quality kept | Code | Expert questions (Humanity's Last Exam) |
| --- | ---: | ---: | ---: | ---: |
| 25% plan | 24.3% | 100.3% | 80.1% | 11.8% |
| **25% plan, code to GPT-5** | **29.4%** | **101.6%** | **89.1%** | 11.8% |
| 25% plan, code and expert questions to GPT-5 | 70.2% | 105.4% | 89.1% | 24.3% |
| GPT-5 alone | 100% | 100% | 89.1% | 26.3% |

Code costs 5 points more and is then as good as with GPT-5. Expert questions are different: they make up 47% of GPT-5's whole bill,
and GPT-5 itself gets only 26% of them right. So that gap is a price, not a bug, and the user chooses. This experiment was made
after the weakness was known. Nothing in it was tuned on the test questions.

- **The mix of questions decides the number.** Without SimpleQA, the 25% plan keeps 91.8% instead of 100.3%. Random
  keeps 88.8% there, and the answer check adds almost nothing over the question alone (91.3%).
- **A router must be trained again when the models change.** The router trained on the 2023 models below was worse than
  random on the 2025 models: it cost 81% and kept 95.8%, where random keeps 99.5% for that money.
- **Retraining is cheap.** With 1,000 graded questions (about $29 of GPT-5 answers) the 25% plan kept 101.9% on the
  first test split, against 103.2% with all 8,966.
- **New kinds of question get no benefit.** Trained without a benchmark, the router was no better than random on it. Only
  MMLU-Pro kept a gain of 2.9 points.
- **Choosing among twelve models from the question alone** was no better: 102.0% at 23% on the first split, where the
  pair with a check kept 103.3%.

### Live models of 2026

A small check with models that can be called for free: 380 questions, gpt-oss-20b as the cheap model (63.9% right) and
gpt-oss-120b as the strong one (73.2%). The strong model costs only twice as much.

- **The answer check can't pay here.** Two cheap answers already cost as much as one strong answer. Sending on when they
  differ costs 132% of always asking the strong model. The gateway knows this from its price list and skips the check.
- **Deciding from the question alone** kept 94.2% at 69% of the cost, against 92.3% for a random mix. The difference of 2 points
  (95% interval -1.5 to 5.2) is too small to prove a gain with 380 questions.
- **The answers are noisy.** Ten questions shared one request, to stay inside the free limit. The same small model got 63.9% on
  one try and 54.7% on another.

So on this pair the gateway works, but it saves little. It is made for pairs whose prices lie far apart.

### Models of 2023, where the method was developed

RouterBench compares GPT-4 Turbo with Yi-34B. On 7,295 test prompts the router kept **96.3% of GPT-4's quality (95%
interval 95.6 to 97.0) at 38.8% of its cost**, with thresholds fixed on other prompts beforehand. Ten other random splits give
95.7% on average (95.2 to 96.0).

![Cost against quality, models of 2023](results/figures/cost_quality.png)

| Planned cost | Actual cost | Quality kept (95% interval) | Random mix at the same cost |
| ---: | ---: | ---: | ---: |
| 20% | 20.0% | 90.2% (89.2 to 91.2) | 83.7% |
| 30% | 29.2% | 93.4% (92.5 to 94.3) | 85.5% |
| **40%** | **38.8%** | **96.3% (95.6 to 97.0)** | **87.5%** |
| 50% | 48.4% | 97.7% (97.1 to 98.4) | 89.4% |
| 60% | 58.9% | 99.0% (98.4 to 99.6) | 91.6% |
| 70% | 68.4% | 99.8% (99.3 to 100.3) | 93.5% |

#### Where the gain comes from

![Where the gain comes from](results/figures/where_gain_comes_from.png)

- Ranking prompts by predicted gain alone is close to useless (4% of the possible gain).
- Dividing by predicted cost helps most. A rule with no quality model at all, "escalate the cheapest
  prompts first", already captures 23%.
- Checking the cheap answer adds a real improvement: 11 points over the same model without the check
  (95% interval 9 to 14, compared on the same prompts), and 8 points over the best question-only
  router tested.
- Removing the embedding model did not hurt, so it was removed.
- A tuned nearest-neighbour router (33%) matches LightGBM (33%) when both see only the question. This
  agrees with [The Routing Plateau](https://arxiv.org/abs/2606.07587).

#### Where it fails

**New kinds of question.** Trained without a whole family of tasks, the router is worse than random
on HellaSwag (-14%) and close to random on GSM8K maths (3%). It recovers most of the gain after 250
to 500 graded examples. On MMLU it transfers well, and adding a few examples does not help.

![New kinds of question](results/figures/new_tasks.png)

**Small price gaps.** Checking needs two extra calls. It pays off only when the strong model costs
about five times more than the cheap one. The gateway therefore reads its own price list at the start and
takes thresholds fitted for that gap. With a small gap it decides from the question alone.

| Strong model costs | Quality kept at about 80% of its cost | at about 50% | Prompts checked |
| ---: | ---: | ---: | ---: |
| 2 times the cheap one | 96.1% | 80.7%, the cheap model alone | 0% |
| 5 times | 98.7% | 94.2% | 35% / 15% |
| 15 times | 100.3% | 96.8% | 50% |

![Price gap](results/figures/price_gap.png)

**Expensive prompts.** At the 40% plan it misses 5.7% of prompts where GPT-4 would have been better.
Most are long maths problems, which cost the most to escalate.

**Near-twins and splits.** 359 test prompts (5%) are nearly the same as a training prompt. Without them the result is
96.2% at 38.7%. In the ten other splits, twins always stay together.

**Low cost does not mean few strong calls.** At the 40% plan, 58% of prompts still reach GPT-4. They
are the short, cheap ones.

### Speed

With pretend models that answer instantly, on 4 CPU cores and one server process:

| Users at once | Decision only, p50 / p95 | Full request, p50 / p95 | Full requests per second |
| ---: | ---: | ---: | ---: |
| 1 | 1.8 / 2.2 ms | 3.4 / 4.5 ms | 286 |
| 10 | 10.5 / 15.0 ms | 27 / 47 ms | 344 |
| 50 | 60 / 88 ms | 128 / 350 ms | 318 |

Peak memory was 217 MB. This is the gateway's own delay. In real use the models take most of the
time, and a checked request that escalates waits for two rounds of calls.

[`docs/EVALUATION.md`](docs/EVALUATION.md) explains the splits, the leakage checks and the metrics.

## Data

**Models of 2025:** [LLMRouterBench](https://huggingface.co/datasets/NPULH/LLMRouterBench) (MIT licence for its own part)
holds recorded answers, scores and token counts. 11,668 questions from 8 benchmarks and 12 models are used, plus one
commercial router. Preparation, in `scripts/16_prepare_2025.py`:

- 405 questions were removed because a model's call had failed and was counted as a wrong answer.
- Costs were computed again from the tokens with one price per model, because a few files had used other prices.
- 1,238 questions have a nearly identical twin. Twins always share a split, so none can leak into the test part.
- Agent benchmarks were left out, because they have no single answer to check.

The demo shows only questions from MMLU-Pro and SimpleQA. The authors of GPQA and Humanity's Last Exam ask people not to
publish theirs.

**Models of 2023:** [RouterBench](https://huggingface.co/datasets/withmartian/routerbench): 36,497 prompts from 86 tasks,
with the reply, score and cost of 11 models. Its page states no licence, so a script downloads it and
nothing is redistributed here.

**RouterBench's maths scores needed repair.** All 7,450 maths prompts carried partial grades. 7,122 correct GPT-4
answers were scored below 1. They were graded again against the original
[GSM8K](https://huggingface.co/datasets/openai/gsm8k) answers, which moved GPT-4's maths score from
0.659 to 0.956. In a sample of 28 replies accepted only by the looser rule, 27 were right. See
[`DECISIONS.md`](DECISIONS.md), entry 1.

The split is 60/20/20 within each task. Repeated prompts always stay in the same part.

## Run it

Python 3.12 or newer. On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,experiments]"
pytest                                   # 57 tests, offline, about two seconds
```

**Start the gateway.** Any provider with a chat-completions API works. The example uses Groq.

```bash
cp .env.example .env                     # then fill in PROVIDER_API_KEY
uvicorn llm_router.gateway.app:create_app --factory --env-file .env
```

Open http://localhost:8000 for the dashboard and http://localhost:8000/docs for the API.

**With Docker:** `docker build -t llm-router .` then `docker run --env-file .env -p 8000:8000 llm-router`.

**Rebuild every result.** Run the scripts in `scripts/` in number order. All settings are in
`config.yaml`. The slowest is `02_embed.py`, about 20 minutes on 4 CPU cores. Script 14 calls live models and needs an
API key. Script 16 reads a 1.3 GB archive that it downloads.

## API

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/chat/completions` | Answer a request. The reply says which model was used, why, and what it cost |
| `POST /v1/route` | Decision 1 only, no model is called |
| `POST /v1/check` | Decision 2 only, for replies you already have |
| `POST /v1/feedback` | Record whether an answer was correct |
| `GET /v1/examples` | Recorded questions, and the router's decision on each, for the demo page |
| `GET /v1/stats`, `GET /metrics`, `GET /health` | Dashboard data, Prometheus metrics, health check |

The gateway also handles retries, a backup when a model is down, a cache for identical requests, a
monthly budget limit, an access key and a rate limit. Prompt text is never stored.

## Limits

- **It has to be retrained for new models and new kinds of question.** Both were measured above.
- **The headline depends on the mix.** Benchmarks are not your traffic. On code and expert questions GPT-5 stays clearly
  better than the plain 25% plan. The guess of the kind was tested on contest-style programming tasks only.
- **The costs are list prices times recorded tokens**, without discounts for cached or batched requests.
- **Quality means the benchmark's own score**, not what users prefer.
- **No streaming, tool calls or images.** Such requests are refused with a clear message.
- **One process, one SQLite file.** On a free host the file is lost at each restart, and the budget
  counter with it. Several servers would need a shared database.
- **The rate limit counts callers by address**, so behind a proxy all callers share one limit.

## Possible next steps

Retrain from `/v1/feedback`, and add streaming for requests that go straight to the strong model.

## Files

```
src/llm_router/          features, models, policies and the trained bundle
src/llm_router/gateway/  the web service and dashboard
scripts/                 numbered experiments, 01 to 19
results/                 every number and chart in this file
models/                  the trained routers for 2023 and 2025, as plain text
docs/                    how it was evaluated, study guide, interview questions, deployment
```

Built with an AI assistant. [`DECISIONS.md`](DECISIONS.md) records each choice and the experiment
behind it.
