# LLM cost router

Companies overpay for language models by sending every request to the most expensive one. This
gateway sends each request to a cheap model first when that makes sense, checks the cheap answer,
and pays for the strong model only when it is likely to be worth its price.

**Result on models of 2025:** the router matched **GPT-5's average quality at a quarter of its cost**. It kept 100.9%
of GPT-5's quality (95% interval 99.6 to 102.2) at 25.0% of the cost, on 11,263 questions that were each tested by a router
that had never seen them. The same money spent on GPT-5 at random keeps 95.0%.

**Two things to know with it.** "Average" matters: GPT-5 stays better on code and expert questions, and when every benchmark counts the
same the router keeps 95.5%. And a simple table that only guesses the kind of question already keeps 98.3% for the same money.
[Both are explained below](#models-of-2025).

![Cost against quality on models of 2025](results/figures/models_of_2025.png)

## How it works

```mermaid
flowchart LR
    A[Request] --> B{Cache, budget}
    B -->|new| C{Decision 1:<br/>read the prompt}
    C -->|worth it already| S[Strong model]
    C -->|not worth it| K[Return cheap answer]
    C -->|unsure| D[Cheap model<br/>on multiple choice also a second one]
    D --> E{Decision 2:<br/>check the answer}
    E -->|good enough| K
    E -->|strong model is worth its price| S
    S --> R[Return strong answer]
```

Both decisions estimate the same thing: **how much quality the strong model would add, per dollar it
would cost**. Decision 2 also sees the cheap reply. On multiple choice it also sees whether a second cheap model picks the same
option. Each decision is a small LightGBM model that reads 10 or 16 simple numbers. The strong model's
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

Streaming works too, with `stream=True`. `auto-0.25` asks for about 25% of the strong model's cost. Plans from 0.1 to 0.7 are available when the strong
model costs much more than the cheap one. With a small price gap only the higher plans are possible.

## Results

Every number comes from the files in [`results/`](results).

### Models of 2025

GPT-5 is the strong model, Qwen3-235B the cheap one (40 times cheaper), and DeepSeek-V3.1 gives the second
opinion on multiple choice.

**How it was tested.** The questions are divided into five parts. A router trains on four of them, chooses its settings there, and is tested on
the fifth. This is done for each part, and the whole thing four times with other divisions. So every question is tested, and never by a router that
has seen it or a nearly identical one. The intervals come from drawing groups of similar questions again.

| Planned cost | Actual cost | Quality kept (95% interval) | Question only, same money | Random mix, same money |
| ---: | ---: | ---: | ---: | ---: |
| 10% | 10.0% | 97.4% (96.0 to 98.8) | 95.4% | 94.0% |
| **25%** | **25.0%** | **100.9% (99.6 to 102.2)** | **98.7%** | **95.0%** |
| 40% | 39.3% | 102.8% (101.6 to 104.1) | 100.1% | 95.9% |
| 50% | 49.2% | 103.6% (102.5 to 104.9) | 101.1% | 96.6% |
| 70% | 69.2% | 105.0% (103.9 to 106.1) | 103.0% | 97.9% |

More than 100% is possible because Qwen3 knows some facts that GPT-5 does not. Qwen3 alone keeps 93.5% at 2.4% of the cost.

**What each step adds.** Every rival gets the same money as the router:

![What each step adds](results/figures/same_money.png)

The simplest useful rule guesses the benchmark from the words and looks up an average gain in a table. It keeps 98.3%. The router is 2.5 points better
(1.9 to 3.1), and 2.1 of those points come from reading the cheap answer. From the question alone it is hardly better than the table.

**What the average hides.** Share of right answers with the 25% plan:

![By benchmark](results/figures/by_benchmark_2025.png)

| Benchmark | Questions | Qwen3 alone | Router | GPT-5 alone |
| --- | ---: | ---: | ---: | ---: |
| SimpleQA, short facts | 4,291 | 54.0% | 57.2% | 48.0% |
| MMLU-Pro, exams | 2,946 | 83.2% | 87.5% | 87.9% |
| Humanity's Last Exam | 1,977 | 9.8% | 12.5% | 26.2% |
| LiveCodeBench, code | 959 | 68.4% | 84.3% | 89.2% |
| Arena-Hard, open requests (judge's score) | 720 | 73.5% | 72.6% | 70.8% |
| GPQA, science | 198 | 58.6% | 81.3% | 84.9% |
| LiveMathBench and AIME, competition maths | 172 | 77.9% | 77.9% | 84.9% |

**Equal on average is not equal on each question.** With the 25% plan, 9.4% of the answers are worse than GPT-5's would have been, and 9.9% are better.
The two cancel out in the average. Where a wrong answer does real harm, an app should ask for the model `strong`, which never returns a cheap answer.

**The mix of questions decides the number.** SimpleQA is 38% of the questions, and there the cheap model is simply better. So the same router was
scored again with other weights:

| Weights | Quality kept at the 25% plan | Random mix, same money |
| --- | ---: | ---: |
| Every question counts the same (headline) | 100.9% (99.6 to 102.2) | 95.0% |
| Every benchmark counts the same | 95.5% (93.5 to 97.5) | 90.2% |
| Without SimpleQA, trained again, ten random splits | 93.3% (lowest 91.7, highest 95.3) | 88.8% |

![Other mixes](results/figures/other_mixes.png)

In 10,000 mixes with random weights the router beats the random mix every time, but it reaches GPT-5 in only 7% of them. When every benchmark counts the
same, matching GPT-5 takes 78% of its cost, so the saving shrinks to about 22%. **The router always spends better than chance. Whether it can
replace GPT-5 depends on your questions.**

**The gap on code can be closed.** With the setting `ALWAYS_STRONG=code`, the gateway recognises programming tasks from their words
and sends them straight to GPT-5. These are averages of ten random splits, so the first row differs a little from the table above:

| Setting | Cost | Quality kept | Code | Expert questions (Humanity's Last Exam) |
| --- | ---: | ---: | ---: | ---: |
| 25% plan | 24.5% | 101.9% | 84.7% | 12.9% |
| **25% plan, code to GPT-5** | **27.6%** | **102.5%** | **89.1%** | 13.0% |
| 25% plan, code and expert questions to GPT-5 | 68.5% | 106.0% | 89.1% | 24.5% |
| GPT-5 alone | 100% | 100% | 89.1% | 26.3% |

Code costs 3 points more and is then as good as with GPT-5. Expert questions are different: they make up 47% of GPT-5's whole bill,
and GPT-5 itself gets only 26% of them right. So that gap is a price, not a bug, and the user chooses. This experiment was made
after the weakness was known. Nothing in it was tuned on the test questions.

**What else was measured**

- **The router's promises are kept.** Sorted into ten groups by the gain it expects from GPT-5, the real gain differs by 0.7 points on average
  ([chart](results/figures/calibration.png)). That is why it can trade quality against money, although it is often wrong about a single question: only 21% of the
  questions it sends to GPT-5 get a better answer there.
- **One more right answer costs 14 cents with this plan,** counted from Qwen3 alone. Always asking GPT-5 instead of Qwen3 costs 70 cents for each one.
  The larger plans are worth it only when a mistake costs more: 34 cents for the step from 25% to 40%, 57 cents from 40% to 50%.
- **The first version had learned its training questions by heart.** Its trees were copied from the larger 2023 data, and it asked for a second opinion
  every time. In this test it keeps 99.5%. Smaller trees, and a second opinion only on multiple choice, brought 1.4 points (1.0 to 1.8).
- **A router must be trained again when the models change.** The router trained on the 2023 models below was worse than
  random on the 2025 models: it cost 81% and kept 95.8%, where random keeps 99.5% for that money.
- **Retraining is cheap.** With 1,000 graded questions (about $29 of GPT-5 answers) the 25% plan kept 102.3% at 20% of the cost on the
  first test split, against 104.8% at 23% with all 8,966.
- **New kinds of question get little benefit.** Trained without a benchmark, the router had a proven gain over random only on MMLU-Pro
  (2.7 points, 1.0 to 4.4).
- **Choosing among twelve models from the question alone** was no better: 101.8% at 25% on the first split, where the
  pair with a check kept 104.4% at 21%.
- **No single model fills the gap.** Every other model in the data that costs less than GPT-5 has fewer right answers than Qwen3, when every
  question counts the same.

### Live models of 2026

A small check with models that can be called for free: 380 questions, gpt-oss-20b as the cheap model (63.9% right) and
gpt-oss-120b as the strong one (73.2%). The strong model costs only twice as much.

- **A check can't pay here.** Checking every answer costs 128% of always asking the strong model. The gateway knows this from its price list, and
  its usual plan decides from the question alone.
- **No proven saving.** That plan kept 98.9% at 85% of the cost, against 96.4% for a random mix. The difference of 2.5 points
  (95% interval -0.3 to 5.5) is too small to prove a gain with 380 questions. The plan was meant to cost 60%, so limits fitted on one pair of models
  don't fit another.
- **The answers are noisy.** Ten questions shared one request, to stay inside the free limit. The same small model got 63.9% on
  one try and 54.7% on another.

So on this pair the gateway works, but it saves nothing that I can prove. It is made for pairs whose prices lie far apart.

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

**Small price gaps.** Checking needs two extra calls. With this pair it pays off only when the strong model costs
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

On a slower machine the same test gave 167 to 242 full requests per second, and the code before streaming was added was just as slow there
(`results/load_test_slower_machine.json`). So the machine decides, not the last change. Peak memory was 217 MB. This is the gateway's own delay. In real use the models take most of the
time, and a checked request that escalates waits for two rounds of calls.

[`docs/EVALUATION.md`](docs/EVALUATION.md) explains the splits, the leakage checks and the metrics.

## Data

**Models of 2025:** [LLMRouterBench](https://huggingface.co/datasets/NPULH/LLMRouterBench) (MIT licence for its own part)
holds recorded answers, scores and token counts. 11,668 questions from 8 benchmarks and 12 models are used, plus one
commercial router. Preparation, in `scripts/16_prepare_2025.py`:

- 405 questions were removed because a model's call had failed and was counted as a wrong answer. With all of them counted as wrong, the
  25% plan keeps 100.0% at 25.9%, so this rule doesn't make the result.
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
pip install -c constraints.txt -e ".[dev,experiments]"   # the exact versions behind the results
pytest                                   # 80 tests, offline, about two seconds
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
API key. Script 16 reads a 1.3 GB archive that it downloads, and needs `02_embed.py 2025` after it. Script 20 makes the headline: `run`, then
`report`, about four minutes.

## API

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/chat/completions` | Answer a request. The reply says which model was used, why, and what it cost |
| `POST /v1/route` | Decision 1 only, no model is called |
| `POST /v1/check` | Decision 2 only, for replies you already have |
| `POST /v1/feedback` | Record whether an answer was correct |
| `GET /v1/examples` | Recorded questions, and the router's decision on each, for the demo page |
| `GET /v1/stats`, `GET /metrics`, `GET /health` | Dashboard data, Prometheus metrics, health check |

As `model`, send `auto`, a plan such as `auto-0.25`, or `strong` for requests where a cheap answer would be a risk. `strong` never falls back to the cheap
model: if GPT-5 is down or the budget is used up, the caller gets an error.

**Streaming.** An answer is passed on piece by piece as soon as it is certain that it will be the one: at once if the question settles it, or after the check when the
strong model takes over. A cheap answer that has to be checked comes in one piece, because nothing may be shown that could still be replaced.

**Users.** `GATEWAY_KEY` is one key for everybody. `USER_KEYS="asha:key1:5, ravi:key2"` gives each user a key, a rate limit of their own and, if you like, a monthly budget
in dollars. The log and the database hold the name, never the key.

The gateway also handles retries, a backup when a model is down, a cache for identical requests, a
monthly budget, an access key and a rate limit. When the budget is used up, only the cheap model answers. Prompt text is never stored.

## Limits

- **It has to be retrained for new models and new kinds of question.** Both were measured above.
- **The headline depends on the mix.** Benchmarks are not your traffic. On code and expert questions GPT-5 stays clearly
  better than the plain 25% plan. The guess of the kind was tested on contest-style programming tasks only.
- **The large share of facts helps the cheap model.** Qwen's own model card shows SimpleQA rising from 12% to 54% between two versions. Nobody outside can
  tell whether it saw such questions in training. That is one more reason to read the row where every benchmark counts the same.
- **Benchmark questions come with instructions** such as "answer with the letter". Without them the router keeps 99.7% instead of 100.9%.
- **A judge model graded 62% of the questions.** I checked the largest part, the facts, without a judge: an answer counts if it contains the known one. The router then
  keeps 100.6%, against 95.3% for a random mix.
- **One recorded answer per question.** Another try can go differently, and that luck is not in the intervals.
- **The costs are list prices times recorded tokens**, without discounts for cached or batched requests.
- **Quality means the benchmark's own score**, not what users prefer.
- **No tool calls or images.** Such requests are refused with a clear message.
- **Some calls are paid but not counted:** one that timed out and was tried again, and a stream that broke in the middle.
- **Long conversations.** The decision reads the system text and the last user message only.
- **The budget is a brake, not a wall.** The cheap model still costs a little after it, and requests already running are finished.
- **Statistics are public.** `/v1/stats` and `/metrics` need no key. They hold counts and costs, no text.
- **One process, one SQLite file.** On a free host the file is lost at each restart, and the budget
  counter with it. Several servers would need a shared database.
- **Without `USER_KEYS`, the rate limit counts callers by address**, so behind a proxy all callers share one limit.

## Possible next steps

Retrain from `/v1/feedback`, and send a small random share of requests to both models, to notice when the traffic changes.

## Files

```
src/llm_router/          features, models, policies and the trained bundle
src/llm_router/gateway/  the web service and dashboard
scripts/                 numbered experiments, 01 to 20
results/                 every number and chart in this file
models/                  the trained routers for 2023 and 2025, as plain text
docs/                    how it was evaluated, study guide, interview questions, deployment
```

Built with an AI assistant. [`DECISIONS.md`](DECISIONS.md) records each choice and the experiment
behind it.
