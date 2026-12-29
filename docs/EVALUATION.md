# How this project was evaluated

Read this before an interview. Every number comes from `results/`. The headline is made by `scripts/20_tests_against_the_result.py`, the leakage checks on
the older data by `scripts/15_leakage_checks.py`. The questions an interviewer may ask are in [`INTERVIEW.md`](INTERVIEW.md).

## The answer in one minute

> A router is not right or wrong, it trades money for quality. So I measure how much of the strong model's quality is left at a given cost, and I compare
> with others that spend **the same money**: a random mix, and a simple table that only guesses the kind of question.
> On 11,263 questions, each tested by a router that had never seen it or a near-copy of it, mine keeps 100.9% of GPT-5's average quality at 25% of its cost. The
> interval is 99.6 to 102.2. Random keeps 95.0%, the table 98.3%.
> Then I attacked the result. The first version had learned its questions by heart, and I fixed that. And the number depends on the mix of questions: when every
> benchmark counts the same it is 95.5%, so I would measure on your traffic before I promise anything.

## The whole test in one picture

```mermaid
flowchart LR
    Q[11,263 questions<br/>near-copies in one group] --> F[5 parts]
    F --> L[4 parts: learn, choose<br/>settings, set limits]
    F --> T[1 part: test]
    L --> R[A router]
    R --> T
    T -->|every part once,<br/>four rounds| N[100.9% at 25.0%]
    N --> I[Draw groups again<br/>2,000 times: 99.6 to 102.2]
```

The project has two data sets. **RouterBench** with models of 2023 is where the method was developed (sections 1 to 5). **LLMRouterBench** with models of 2025 gives
the headline (section 6).

## 1. Preparing the data

RouterBench: 36,497 prompts from 86 tasks, with the reply, score and cost of 11 models.

| Step | What was wrong | What I did | Effect |
| --- | --- | --- | --- |
| Labels | All 7,450 maths scores were partial grades. 7,122 right GPT-4 answers were below 1 | Graded again against the original GSM8K answers | GPT-4's maths score 0.659 to 0.956 |
| Check of that repair | A looser matching rule can accept wrong answers | Read 28 replies that only the looser rule accepts | 27 right, 1 unclear |
| Repeated prompts | The same prompt twice would stand in training and test | Every repeat stays in one part | No exact copy is shared |
| Long prompts | The question often stands at the end | Kept the end, not the start | 4.3% against 2.2% of the possible gain, a weak preference |

**Why not drop the maths prompts?** They are 20% of the data and the most expensive ones. **Why not round the scores?** Then 7,122 right answers would stay partly wrong.

## 2. The split

| Part | Prompts | Used for |
| --- | ---: | --- |
| Training, 60% | 21,897 | The two LightGBM models and the cost model |
| Validation, 20% | 7,305 | Every choice: features, second model, limits of each plan |
| Test, 20% | 7,295 | The final numbers |

**Divided inside each task**, so each part has the same mix. **Why not at random over everything?** Small tasks could end up in one part only. **Why not only by task?** That answers another question, "what
about a new kind of prompt", and is reported apart (section 6).

## 3. Leakage: what could go wrong, and what I found

| Risk | Check | Found | Effect on the result (quality kept at cost) |
| --- | --- | --- | --- |
| Exact copies | Kept together by the split | By design | none |
| Near-copies, the same template with one word changed | Compared all prompts | 359 of 7,295 test prompts (4.9%) have one in training | Without them: 96.2% at 38.7% |
| The same, more strictly | A new split with all near-copies together | | 95.5% at 39.7% |
| A lucky split | Ten splits with near-copies together | | **95.7% on average (95.2 to 96.0)**, cost 38.7 to 41.4% |
| Limits tuned on the test part | Done on purpose | | 96.4% at 40.0%, so little to gain by cheating |
| The true bill instead of the predicted one | Done on purpose. In use nobody knows the bill before the answer | | 96.5% at 38.8% |
| Training on the test part | Done on purpose | | 97.4%. This is what a leak would look like |

The honest number is therefore **"about 96%"**. The planned test says 96.3%, ten other splits 95.7%.

48% of the Chinese test prompts and 23% of Winogrande have a near-copy in training, but only 6% of MMLU and almost none of maths and HellaSwag.

## 4. Metrics, and why these

- **Quality kept at a cost.** What a buyer asks for.
- **Gain over a random mix, as a share of a perfect router's gain** (41.7%). One number for the whole curve, to compare models. 0 is random, 100 is perfect.
- **Not accuracy.** "80% of the decisions were right" hides that one wrong decision can cost a hundred times more than another.
- **95% intervals by drawing prompts again**, and differences between two routers on the same prompts.

**Compared with:** always cheap, always strong, a random mix, "cheapest prompts first" with no model (23% of the gain), nearest neighbours (33%), and a perfect router.

**Is there enough data?** Quality kept at the 40% plan by number of training prompts:

| 250 | 1,000 | 2,500 | 5,000 | 10,000 | 21,897 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 93.6% | 93.8% | 94.3% | 94.8% | 95.4% | 96.3% |

It still rises, so more graded prompts would help a little.

### Would another metric tell another story?

The main metrics were fixed before the test. This table answers "why this one, and why not another?". No new number was needed.

| Other metric | Why it is not the main one | Does it add something? |
| --- | --- | --- |
| Area under the cost and quality curve | It is already here: the 41.7% is this area above the random mix, divided by the same area of a perfect router. The bare area looks high for every router, because even a random mix keeps 87.5% at this cost. | Yes, for comparing routers. A buyer still needs one point: quality at a cost. |
| ROC-AUC or F1 of "does this prompt need the strong model?" | Every prompt counts the same there. In the bill, a long prompt can cost a hundred times more than a short one. | No. A router can win on AUC and lose on money. |
| Error of the predicted gain (RMSE) | Only the order of the prompts decides who goes to the strong model. | As a check: predicted and real gain agree in tenths of the prompts (0.284 and 0.274 in the ninth), so the cost limits can be trusted. |
| Average quality alone | "Always the strong model" wins it. | Only next to the cost. |
| Votes by people or by a judge | The benchmark already has graded answers, and a judge would add its own errors. | It would for open questions such as writing, which this test covers little. |

**Weak point:** an average can hide a weak subject. That is why the results are also given by subject, and why code can always go to the strong model.

## 5. Challenge, fix, effect

| Challenge | Fix | Effect |
| --- | --- | --- |
| Predicting quality alone was useless | Divide the expected gain by the expected cost | 4% to 33% of the possible gain |
| A simple rule might do the same | Tested it: cheapest prompts first | It gets 23%, so two thirds of that jump is cost, and I say so |
| Every model on the question stopped at 33% | Look at the cheap answer, and at a second cheap model | 33% to 42% |
| A score outside its own interval | Ties followed the order of the file. Now in random order, with a test | The bug is gone |
| The checks cost too much when prices are close | The gateway reads the prices and skips the check | See the price gap table in the README |
| 2025: the trees knew their questions by heart (68% of the gain in training, 24% on new questions) | 200 trees with 7 leaves instead of 400 with 31 | With the next row: 99.5% to 100.9% for the same money |
| 2025: the second opinion was copied from 2023 without asking if it still helps | Tested always, never, and only on multiple choice | Always is 0.6 points worse than only on multiple choice |
| 2025: the lowest and highest of ten splits looked like a confidence interval | Nested cross-validation, every question tested once | A real interval: 99.6 to 102.2 |

## 6. Does it hold outside this test?

**New kinds of prompt.** Trained without a whole family of tasks, it is worse than random on HellaSwag (-14%) and near random on maths (3%). 250 to 500 graded examples repair most of it.

**Models of 2025.** The whole test again on [LLMRouterBench](https://huggingface.co/datasets/NPULH/LLMRouterBench): 11,263 questions, GPT-5 as the strong model,
Qwen3-235B at 1/40 of its price. 1,238 questions have a near-copy, and copies always stay in one part. Between two different benchmarks there are only 3 such pairs.

| At 25.0% of GPT-5's cost | Quality of GPT-5 kept | The router is better by |
| --- | ---: | ---: |
| **The router** | **100.9% (99.6 to 102.2)** | |
| The same, always asking for a second opinion | 100.3% | 0.6 (0.4 to 0.8) |
| The first version | 99.5% | 1.4 (1.0 to 1.8) |
| A table with the true name of the benchmark | 98.9% | 2.0 (1.4 to 2.6) |
| The router without the cheap answer | 98.7% | 2.1 (1.6 to 2.7) |
| A table that guesses the benchmark from the words | 98.3% | 2.5 (1.9 to 3.1) |
| Random mix | 95.0% | 5.9 (5.2 to 6.5) |
| Qwen3 alone, 2.4% of the cost | 93.5% | |

**What "nested" means.** Everything that is chosen, the size of the trees, when to ask the second model, the limits of each plan, is chosen again in every fold without its test part. If the
plan is chosen inside as well, the result is 100.2% (98.9 to 101.5) at 22.5% of the cost.

**What is still not blind.** The list of settings to choose from comes from looking at 80% of the questions. The other 20% were not looked at. There the router went from 103.3% at 23.6% of the
cost to 104.4% at 21.2%, so the improvement holds on them.

![Learned or remembered](../results/figures/learned_or_remembered.png)

**The mix decides the number.** 38% of the questions are short facts (SimpleQA), and there Qwen3 beats GPT-5.

| Way of counting, 25% plan | Router | Random mix |
| --- | ---: | ---: |
| Every question the same (micro average) | 100.9% | 95.0% |
| Every benchmark the same (macro average) | 95.5% (93.5 to 97.5) | 90.2% |
| 10,000 random mixes, the middle one (90% of them) | 95.5% (89.7 to 100.4) | 90.5% (84.2 to 95.5) |

Counted by benchmark, matching GPT-5 takes 78% of its cost. By kind of question, the router is worse than GPT-5 on code (84% against 89%) and on Humanity's Last Exam (13% against 26%).

![Other mixes](../results/figures/other_mixes.png)

**The router trained on 2023 models is worse than random on 2025 models. So the method carries over, the trained file does not.** It must be trained again for each pair of models.

**Fixing the gap on code.** Programming tasks, recognised from their words, go straight to GPT-5: 89.1% right, the same as GPT-5, for 27.6% of the cost instead of 24.5% (averages of ten random
splits). The same for expert questions as well costs 68.5%. The weakness was known from the test before this was built, so it is a follow-up and not part of the untouched test.

**Who graded?** The data set did. A key or test runs for exams, science, maths and code, and a judge model for the other 62%: SimpleQA, Humanity's Last Exam and Arena-Hard. I graded SimpleQA
again without a judge: an answer counts if it contains the text of the known one. That is stricter for both models (Qwen3 46%, GPT-5 39%), and the headline stays: the router keeps 100.6%, a random mix 95.3%.

**What happens to single answers.** The average hides them (`results/models_of_2025/decisions.json`, one of the four rounds):

| Compared with GPT-5's answer | Share of questions, 25% plan |
| --- | ---: |
| Worse | 9.4% |
| Better | 9.9% |
| Equal | 80.7% |

**Precision, recall, accuracy.** Take "GPT-5 is better" as the thing to find. It is true for 15.4% of the questions.

| | Sent to GPT-5 | Precision | Recall | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| Never send | 0% | | 0% | **85%** |
| 10% plan | 12% | 26% | 20% | 79% |
| 25% plan | 28% | 21% | 39% | 68% |
| 50% plan | 51% | 18% | 59% | 52% |

By accuracy, the best router is the one that does nothing. These numbers count every question the same, and here one question can cost a hundred times more than another. The area under the ROC curve is
0.665: a single question is hard to judge.

**Calibration** is what the method needs. The router promises how many right answers GPT-5 would add. In ten groups, the promise and the real gain differ by 0.7 points on average. So it is unsure
about one question and right about a thousand, like an insurance.

![Calibration](../results/figures/calibration.png)

**Failed calls.** 405 questions where a model's call had failed were removed. If they stay in and count as wrong answers, the result is 100.0% at 25.9% of the cost.

**Live models of 2026.** 380 questions, gpt-oss-20b (63.9% right) and gpt-oss-120b (73.2%) on Groq. The strong model costs only twice as much, so checking every answer can't pay. The usual plan decides from the
question alone. It kept 98.9% at 85% of the cost, 2.5 points better than a random mix (-0.3 to 5.5). That is **no proof of a gain**, and the plan was meant to cost 60%. Ten questions shared a request, so the
answers are noisy: the same small model got 63.9% and 54.7% on two tries.

## 7. What this does not prove

- Benchmark questions are not real traffic, and a benchmark's score is not what users prefer.
- The answers were recorded once per question. Live models can behave differently, and a second try can too. That luck is not in the intervals.
- Qwen3 may have seen SimpleQA-like questions in training. Its [model card](https://huggingface.co/Qwen/Qwen3-235B-A22B-Instruct-2507) shows 12% for the older version and 54% for this one. Nobody outside can tell whether it knows more or was
  prepared for this benchmark. The row where every benchmark counts the same depends less on it.
- Benchmarks put instructions around a question, such as "answer with the letter", and the router can use them. Without them it keeps 99.7%.
- The time until an answer was measured with pretend models only.
