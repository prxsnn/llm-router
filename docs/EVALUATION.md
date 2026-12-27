# How this project was evaluated

Read this before an interview. Numbers come from `results/`, and the checks here from `scripts/15_leakage_checks.py`.

## The answer in one minute

> A router is not right or wrong, it trades money for quality. So I measure how much of the strong model's quality is left at a given cost, against a random mix at the same cost and against a
> rule with no model. Every limit was fixed on a validation part. On 7,295 test prompts it keeps 96.3% of GPT-4's quality at 38.8% of the cost, a random mix keeps 87.5%.
> Then I attacked the result. I looked for near-copies of test prompts in training and made ten new splits with all copies kept together. The average is 95.7%, so my first split was a little lucky.
> And I repeated the whole test on models of 2025.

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

## 5. Challenge, fix, effect

| Challenge | Fix | Effect |
| --- | --- | --- |
| Predicting quality alone was useless | Divide the expected gain by the expected cost | 4% to 33% of the possible gain |
| A simple rule might do the same | Tested it: cheapest prompts first | It gets 23%, so two thirds of that jump is cost, and I say so |
| Every model on the question stopped at 33% | Look at the cheap answer, and at a second cheap model | 33% to 42% |
| A score outside its own interval | Ties followed the order of the file. Now in random order, with a test | The bug is gone |
| The checks cost too much when prices are close | The gateway reads the prices and skips the check | See the price gap table in the README |

## 6. Does it hold outside this test?

**New kinds of prompt.** Trained without a whole family of tasks, it is worse than random on HellaSwag (-14%) and near random on maths (3%). 250 to 500 graded examples repair most of it.

**Models of 2025.** The whole test again on [LLMRouterBench](https://huggingface.co/datasets/NPULH/LLMRouterBench): 11,263 questions, GPT-5 as the strong model, Qwen3-235B at 1/40 of its cost, near-copies kept together.

| | Quality of GPT-5 kept | Cost | Random mix |
| --- | ---: | ---: | ---: |
| Test, 2,297 questions | 103.3% (100.3 to 106.3) | 23.6% | 98.2% |
| **Ten other splits, average** | **100.3% (97.7 to 102.8)** | 24.3% | 95.7% |

Quote the second row, because the first is a lucky split. More than 100% is possible since the cheap model is right on some questions that GPT-5 misses. It is worse on code (0.80 against 0.89) and on Humanity's Last Exam (0.12 against 0.26).
The router trained on 2023 models is worse than random on 2025 models. **So the method carries over, the trained file does not.** It must be trained again for each pair of models.

**Fixing the gap on code.** Programming tasks, recognised from their words, go straight to GPT-5: 89.1% right, the same as GPT-5, for 29.4% of the cost instead of 24.3%. The same for expert questions costs 70.2%. The weakness was known from the
test before this was built, so it is a follow-up and not part of the untouched test.

Without the short fact questions (SimpleQA) the same plan keeps 91.8%, against 88.8% for a random mix. So the number depends on the mix of questions.

**Live models of 2026.** 380 questions, gpt-oss-20b (63.9% right) and gpt-oss-120b (73.2%) on Groq. The strong model costs only twice as much, so a check can't pay and the gateway switches it off. Deciding from the
question alone kept 94.2% at 69% of the cost, 2.0 points better than a random mix (-1.5 to 5.2). That is **no proof of a gain**. Ten questions shared a request, so the answers are noisy: the same small model got 63.9% and 54.7% on two tries.

## 7. What this does not prove

- Benchmark questions are not real traffic, and a benchmark's score is not what users prefer.
- RouterBench's models are from 2023.
- The answers were recorded, so the live models can behave differently.

## 8. Questions to expect

**How do you know there is no leakage?**
I looked for it. 4.9% of the test prompts have a near-copy in training. Without them the result moves by 0.1 points, and with a split that keeps copies together it is 95.7% on average. I also leaked on purpose, to know what it looks like: 97.4%.

**Why did you not split with the near-copies from the start?**
I only kept exact copies together. I found the near-copies later, when I tried to break the result. That is why I report both.

**Why LightGBM, and not a neural network?**
On the question alone, four kinds of models all stopped near the same gain. The limit was the information, not the model. So I looked for new information, the cheap answer.

**Why remove the embedding model, if it could help?**
On validation both were equal (40.2% and 40.4%). Equal means the simpler one wins. That the test score was better without it is a bonus, not the reason.

**How do you know the scores are right?**
I didn't trust them. GPT-4 at 66% on school maths looked wrong, so I read the data and graded it again.

**What would you watch in production?**
The share of prompts sent to the strong model, the real bill against the plan, and a small random share that goes to both models and is graded.
