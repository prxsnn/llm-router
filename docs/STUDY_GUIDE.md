# Study guide

Read this in order. Each part has the idea, a picture or worked example, the file to open, and curious
questions with answers. Cover the answers, say yours out loud, then compare.

| Part | Topic | Time |
| --- | --- | --- |
| 1 | The problem | 20 min |
| 2 | The data and its broken labels | 40 min |
| 3 | The cost curve and gain captured | 60 min |
| 4 | Gain per dollar | 40 min |
| 5 | The models | 90 min |
| 6 | Checking the cheap answer | 60 min |
| 7 | Two decisions and fixed thresholds | 60 min |
| 8 | Where it breaks | 45 min |
| 9 | The same test with GPT-5 | 60 min |
| 10 | The gateway | 90 min |
| 11 | Prove that you own it | 2 to 3 hours |

---

## 1. The problem

Think of a hospital. A junior doctor costs little and handles most visits well. A specialist costs 18 times
more. Sending everyone to the specialist wastes money. Sending nobody hurts patients. The skill is **triage**:
who needs the specialist?

Here the junior is Yi-34B ($0.19 per 1,000 prompts, 67% right) and the specialist is GPT-4 Turbo ($3.29 per
1,000 prompts, 84% right).

```mermaid
pie title What happens when both answer the same prompt
    "Same score, GPT-4 adds nothing" : 73.4
    "GPT-4 is better" : 21.7
    "Yi is better" : 4.9
```

GPT-4 is worth paying for on only about one prompt in five. The problem is knowing which.

**Curious: why not just use a cheaper good model?**
Prices fall every year, but so does the price of the small models, and people send longer, harder work. A gap
between cheap and strong has remained. If one model were both cheapest and best, no router would be needed.

**Curious: why is it a perfect-router score of 105.6%? How can you beat GPT-4?**
On 4.9% of prompts Yi is better. A perfect router picks Yi there, so it beats always using GPT-4.

---

## 2. The data and its broken labels

Open `scripts/01_prepare.py` and `src/llm_router/data.py`.

RouterBench already holds the reply, cost and score of 11 models on 36,497 prompts. No model has to be called
to test a router. You replay history: "if I had chosen Yi here, what would I have paid and got?"

**The clue.** GPT-4 scored 0.659 on school maths. Scores looked like 0.25, 0.5, 0.75. A maths answer cannot be
75% right. The original grading was noisy, so the answers were graded again from the source data.

**The split.** 60% train (learn), 20% validation (choose), 20% test (report). It is done inside each task so
that every task appears in all three parts. Identical prompts stay together.

**Curious: what goes wrong if the same prompt is in train and test?**
The model can remember it. The test score then measures memory, not skill. This is **leakage**.

**Curious: how do you know the new grading isn't just generous?**
28 replies that only the looser rule accepted were read by hand. 27 were right and one was unclear. The new
rule also lowered Mistral-7B slightly, from 0.412 to 0.406, which a generous rule would not do.

---

## 3. The cost curve and gain captured

Open `src/llm_router/policy.py`. This is the core. Learn it well enough to rewrite it.

A router gives each prompt a score: "how much is it worth sending this to GPT-4?" Sort by score. Send the top
one, then the top two, and so on. Each step gives a point: mean cost and mean quality.

**Worked example, four prompts.** The cheap model costs 1 and the strong model 10.

| Prompt | Router score | Cheap right? | Strong right? |
| --- | ---: | ---: | ---: |
| A | 0.9 | 0 | 1 |
| B | 0.7 | 1 | 1 |
| C | 0.4 | 0 | 1 |
| D | 0.1 | 1 | 1 |

| Sent to strong | Mean cost | Mean quality |
| --- | ---: | ---: |
| none | 1.00 | 0.50 |
| A | 3.25 | 0.75 |
| A, B | 5.50 | 0.75 |
| A, B, C | 7.75 | 1.00 |
| all | 10.00 | 1.00 |

Sending B was a waste. A better router would score C above B and reach 1.00 at a cost of 5.50.

**Gain captured.** Draw a straight line from "always cheap" to "always strong". That line is what random
choice gives. Then:

```
gain captured = (area between your curve and the line)
                ---------------------------------------
                (area between the perfect curve and the line)
```

0 means random. 1 means perfect. Negative means worse than random.

![Curves](../results/figures/cost_quality.png)

**Curious: why is random a straight line?**
Send a random 30% to the strong model. Cost moves 30% of the way, and so does quality, on average.

**Curious: why not use ROC AUC?**
AUC treats every prompt as equal. Here a long prompt can cost 20 times more than a short one, and money is on the
x axis.

**Curious: what is the 95% interval?**
Take the 7,295 test prompts and draw 7,295 again with replacement. Compute the score. Repeat 500 times. The
middle 95% of those scores is the interval. This is the **bootstrap**. It answers "would I say the same thing
with a different set of test prompts?"

---

## 4. Gain per dollar

Open `CostModel` in `src/llm_router/models.py`.

You have 100 rupees. Snack 1 gives 10 units of joy for 50 rupees. Snack 2 gives 6 units for 10 rupees. Ranking
by joy picks snack 1. Ranking by **joy per rupee** picks snack 2, and leaves 90 rupees. This is the
**knapsack** idea.

```
score = predicted quality gain / predicted cost of the strong model
```

The strong model's cost is unknown in advance because nobody knows how long its reply will be. So a small
regression predicts it from the prompt. It predicts the logarithm of the cost, because costs range from tiny
to large and a plain regression would care only about the largest.

| Ranking | Gain captured |
| --- | ---: |
| Predicted gain | 4.3% |
| Cheapest first, no quality model | 22.6% |
| Predicted gain per dollar | 32.8% |

**Curious: which row is the most important?**
The middle one. It shows that two thirds of the improvement needed no intelligence about errors. If you hide it,
a good interviewer will find it.

---

## 5. The models

Open `scripts/03_question_router.py`.

**TF-IDF.** Count words, and give rare words more weight. "The" says nothing, "integral" says a lot.
**Embedding.** A small neural network turns text into 384 numbers so that similar meanings lie close together.
**Nearest neighbours.** Find the 100 most similar training prompts and average how much GPT-4 helped there.
**LightGBM.** Many small decision trees in a row. Each new tree corrects what the earlier ones got wrong.

```mermaid
flowchart LR
    P[Prompt] --> T1[Tree 1<br/>+0.10]
    P --> T2[Tree 2<br/>+0.03]
    P --> T3[Tree 3<br/>-0.02]
    T1 --> S[Sum = predicted gain 0.11]
    T2 --> S
    T3 --> S
```

The target is `strong quality - cheap quality`: 1 when only GPT-4 is right, 0 when they tie, -1 when only Yi is
right.

**Curious: why did a "smarter" model not win?**
All of them read the same question. When very different models stop at the same place, the missing thing is
information, not model power.

**Curious: why 0.03 learning rate and 400 trees?**
A small step per tree with many trees generalises better than a few large steps. `min_child_samples=60` stops
a leaf from being built on a handful of prompts. More and smaller trees were tried on validation. They did not
help.

**Curious: why predict the gain and not "is Yi wrong"?**
If Yi is wrong and GPT-4 is also wrong, escalating buys nothing. Per dollar: gain 32.8%, "Yi is wrong" 28.8%.

---

## 6. Checking the cheap answer

Open `src/llm_router/answers.py` and `scripts/04_answer_check.py`.

Before the exam you can guess whether a student will fail. After reading their answer sheet you can guess much
better. That is the whole idea.

16 numbers go into the check:

- **10 about the question:** characters, words, lines, share of digits, share of non-English characters, question
  marks, number of options, contains code, mean word length, length of the last paragraph.
- **5 about the cheap reply:** characters, lines, share of digits, no answer found, sounds unsure.
- **1 about agreement:** does Mistral-7B give the same final answer?

`final_answer` reduces a long reply to something comparable: a letter, a number, or its words. For free text the
overlap is `shared words / all words`, called **Jaccard**.

**Worked example.** "The cat sat down" and "the cat stood" share {the, cat}. All words are {the, cat, sat,
down, stood}. Overlap = 2/5 = 0.4.

**Curious: why ask a much worse model for a second opinion?**
Mistral-7B is right only 30% of the time, but it costs a quarter of Yi. When a weak and a stronger model still
agree, that is evidence. Yi is right 77.5% of the time when they agree and 64.2% when they do not.

**Curious: can both be wrong together?**
Yes. 15.5% of the missed prompts had agreeing answers. Models trained on similar text share mistakes.

**Curious: why not ask Yi how confident it is?**
RouterBench does not store token probabilities, so it could not be tested. With live models that expose them it
is a good next experiment.

---

## 7. Two decisions and fixed thresholds

Open `src/llm_router/two_stage.py`.

```mermaid
flowchart TD
    Q[Score 1: from the question] -->|high| S[Strong model]
    Q -->|low| C[Cheap answer, no check]
    Q -->|middle| K[Cheap answer + second opinion]
    K --> A[Score 2: from the answer]
    A -->|high| S
    A -->|low| C2[Keep cheap answer]
```

`fit` tries 8 values for the high limit and 7 for the low one. For each pair it finds the escalation limit that
gives the best quality inside the budget. It uses validation prompts only.

**Curious: the curve already looks good. Why bother with fixed thresholds?**
A curve is drawn after seeing the test answers. In production you must choose a number today for tomorrow's
traffic. Fixed thresholds test that. The 40% plan actually cost 38.8%.

**Curious: 58% of prompts go to GPT-4, but the cost is 39%?**
The router prefers prompts that are cheap to escalate. Short multiple-choice questions cost little. Long maths
problems cost a lot, so it holds back there, and most misses are there.

---

## 8. Where it breaks

- **New kinds of question.** Leave HellaSwag out of training and the router does worse than random on it. With
  250 graded examples it recovers. The idea "agreement means correct everywhere" was tested and is wrong.
- **Small price gap.** When GPT-4 is only 2 to 3 times more expensive, two extra calls cost more than they save.
- **New models.** The trained router does not survive a change of models. Part 9 shows it.

**Curious: why would more examples make MMLU slightly worse?**
MMLU covers 57 subjects. Its patterns were already well predicted by the other tasks. A few examples given
extra weight add noise. This is a likely reason, and it was not tested.

**Curious: how would you notice a new kind of question in production?**
Watch the share of each action and the feedback. If the escalated share jumps, or rated answers get worse, the
traffic has changed. This is **drift**.

---

## 9. The same test with GPT-5

Open `src/llm_router/recent.py`, then `scripts/16_prepare_2025.py` and `scripts/17_models_of_2025.py`.

Parts 2 to 8 used GPT-4 and Yi from 2023. Here the strong model is GPT-5 ($28.5 per 1,000 questions, 61% right on these harder
questions) and the cheap one is Qwen3-235B ($0.70, 57% right).

![Models of 2025](../results/figures/models_of_2025.png)

Read the picture from left to right. The dotted line is luck. Orange uses only the question. Blue also checks the cheap answer. The
pale band shows the worst and the best of ten random splits.

**Curious: why ten splits? There was already a confidence interval.**
The interval asks "what if I had drawn other test questions from this same test set?" It can't know that the whole test set was an
easy one. The first split gave 103.3%, the ten others 100.3% on average.

**Curious: why is the cheap model better than GPT-5 on SimpleQA?**
SimpleQA asks for rare facts, such as a year or a name. That is memory, not reasoning. In this benchmark Qwen3 got 55% right and
GPT-5 48%.

![By benchmark](../results/figures/by_benchmark_2025.png)

**Curious: the average is equal, so why isn't it as good as GPT-5?**
Look at the code and expert rows. The router lies between the two models there. Short facts pull the average up again. For a company
that only writes code, this plan would be a step down from GPT-5.

**Curious: then why not just send code to GPT-5?**
That is what the setting `ALWAYS_STRONG=code` does. Code rises from 80% to 89%, and the cost from 24% to 29%. For expert questions the same
trick costs 70%, because GPT-5 thinks longest there and is still wrong three times out of four.

**Curious: why was the old router worse than random?**
It had learned "where does GPT-4 beat Yi?". For GPT-5 and Qwen3 the answer is different, so its scores pointed to the wrong questions.
Its price prediction was wrong too: its 40% plan cost 81%.

**Curious: why is GPT-5's bill hard to predict?**
It thinks before it answers, and you pay for the hidden thinking. A short question can cost a lot. The cheap model's answer gives a hint:
if Qwen3 needed a long text, GPT-5 probably will too.

**Curious: what is a near-twin, and why does it matter?**
"A train travels 60 km in 2 hours" and "A train travels 80 km in 2 hours" are twins. With one in training and one in test, the router
may remember the pattern. `twin_groups` finds them by shared groups of letters and keeps them together.

---

## 10. The gateway

Open `gateway/app.py`, then `service.py`, `providers.py` and `store.py`.

```mermaid
sequenceDiagram
    participant App
    participant Gateway
    participant Cheap
    participant Second
    participant Strong
    App->>Gateway: chat request, model auto-0.25
    Gateway->>Gateway: key, rate limit, cache, budget, decision 1
    par at the same time
        Gateway->>Cheap: messages
        Gateway->>Second: messages
    end
    Gateway->>Gateway: decision 2
    opt worth its price
        Gateway->>Strong: messages
    end
    Gateway->>Gateway: record cost and reason
    Gateway-->>App: answer, model used, reason, cost
```

**Curious: why async?**
A model call is mostly waiting. While one request waits, the same process can serve others, like a waiter who
takes the next order while the kitchen cooks.

**Curious: why does the wait double after each failed try, with some randomness?**
If a provider is overloaded, retrying at once makes it worse. Doubling gives it air. Randomness stops a thousand
clients from returning at the same moment.

**Curious: why cache only when temperature is 0?**
A higher temperature asks for variety. Returning the same answer again would break that.

**Curious: p95 rises from 5 ms to 350 ms with 50 users. Why?**
One Python process does the scoring and the writing. Requests queue for it. More processes or a shared database
are the next step. p95 means 95 of 100 requests are faster than this.

---

## 11. Prove that you own it

Do these without help. They are what an interviewer will probe.

1. **Rewrite `curve`** in `policy.py` from memory. Run `pytest tests/test_core.py`.
2. **Work the four-prompt example** in part 3 with C scored above B.
3. **Predict, then check:**
   - Set `second_opinion` to GPT-3.5. Does gain captured rise or fall? *(It falls on test, from 38.4% to 32.7%
     with the embedding, because the checker costs more than Yi.)*
   - Remove agreement from the features. *(38.4% to 35.6%.)*
   - Rank by predicted gain without dividing by cost. *(Question only: 32.8% to 4.3%.)*
4. **Label mistakes.** Open `docs/mistakes_to_label.csv`: 50 missed and 50 wasted prompts. Look each up in
   `data/table.parquet` and write a cause, such as "cheap model made an arithmetic slip". Count the causes. This is
   your own evidence, and few candidates have it.
5. **Run it.** Start the gateway, send ten prompts, and explain each decision on the dashboard.
6. **Predict the new results, then check** in `results/models_of_2025/`: the 25% plan without SimpleQA *(91.8%)*, the old router's
   40% plan *(costs 81%, keeps 95.8%)*, and training with 1,000 questions *(101.9% on the first split)*.
7. **Explain it in three minutes** to someone who is not technical.
