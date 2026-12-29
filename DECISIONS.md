# Decision log

Each entry says what was tried, what the measurement showed, and what was decided. "Gain captured" is
the share of a perfect router's advantage over random routing: 0% is random, 100% is perfect. Numbers
are on the test split unless an entry says validation. Choices were made on validation.

## 1. Grade the maths answers again

- **Problem.** GPT-4 scored 0.659 on GSM8K in the raw data, far below its known level. Almost every maths
  score was a fraction such as 0.75, although a maths answer is right or wrong.
- **Investigation.** All 7,450 maths prompts had such scores. 7,122 of GPT-4's correct answers were recorded
  below 1.
- **Alternatives.** Drop maths (20% of the data), round the scores, or grade again from the original answers.
- **Decision.** Match every prompt to GSM8K and compare the final number in the reply with the true answer.
- **Result.** GPT-4 moved from 0.659 to 0.956 on maths, and Yi-34B from 0.548 to 0.682.
- **Check.** 28 replies accepted only by the looser matching rule were read by hand: 27 right, 1 unclear.
- **Limit.** A few correct answers written in words, such as "sixth", are still marked wrong.
- **Effect.** The same model trained on the raw scores captures 31.1% instead of 32.8%. Learning survives noisy
  labels, but the reported quality of every model would have been wrong.
- **Lesson.** Look at the labels before training. A strange average is a clue.

## 2. Use the whole cost curve, not accuracy

- **Problem.** "The router is 80% accurate" says nothing about money.
- **Decision.** Move the threshold from strict to loose, plot cost against quality, and measure the area gained
  over random routing as a share of the perfect router's area.
- **Why.** The right threshold is a business choice, so a router should be good at all of them. One number is
  still needed to compare models.
- **Limit.** The area hides where a curve is good. Fixed settings are therefore reported as well.

## 3. Keep the end of long prompts

- **Problem.** The embedding model reads 256 tokens at most. Many prompts start with the same instructions and
  put the question last.
- **Experiment.** LightGBM with the last 1,000 characters captured 4.3%, with the first 1,000 2.2%, with both 3.2%.
- **Decision.** Keep the end. The intervals overlap, so this is a weak preference.

## 4. Divide by the predicted cost

- **Problem.** Ranking prompts by the predicted quality gain captured only 4%. Every question-only
  model landed between -7% and 14%.
- **Hypothesis.** Two prompts can promise the same gain while one costs ten times more. Spending a limited
  budget well means buying the best gain per dollar first, as in the knapsack problem.
- **Implementation.** A ridge regression predicts the strong model's bill from the prompt. Its ranking agrees
  with the true bills (rank correlation 0.95).
- **Result.** The same LightGBM went from 4.3% to 32.8%.
- **Control.** Escalating the cheapest prompts first, with no quality model at all, captures 22.6%. So
  about two thirds of that improvement is cost alone. Reporting 32.8% without this control would oversell the model.
- **Lesson.** Always ask what a trivial rule would score.

## 5. A simple neighbour search is as good as LightGBM on the question

- **Result.** Per dollar: nearest neighbours 33.3% (30.1 to 36.6), LightGBM 32.8% (29.5 to 35.8), logistic
  regression 30.8%, TF-IDF 30.2%.
- **Reading.** Different models hit the same ceiling, so the limit is the information in the question, not
  the model. [The Routing Plateau](https://arxiv.org/abs/2606.07587) reports the same effect.
- **Decision.** Stop tuning question-only models and look for new information.

## 6. Look at the cheap answer before paying for the strong one

- **Hypothesis.** The cheap reply, and whether another cheap model agrees with it, says more about an error
  than the question does.
- **Evidence.** When Yi-34B and Mistral-7B give the same answer, Yi is right 77.5% of the time. When they
  differ, 64.2%.
- **Alternatives for the second model, on test.** Mistral-7B 38.4%, WizardLM-13B 38.0%, Mixtral 35.4%,
  GPT-3.5 32.7%, Claude Instant 31.8%. GPT-3.5's agreement is more informative, but it costs more than Yi
  itself. Mistral-7B was chosen on validation.
- **Result.** Question only 32.8%, plus the cheap reply 35.6%, plus agreement 38.4%.
- **Control.** Agreement as a plain rule with no trained model captures 2% to 15%, so the trained model is needed.

## 7. Remove the embedding model

- **Problem.** The check used 384 embedding numbers and 16 simple ones. The embedding model is the largest and
  slowest part of the gateway.
- **Result.** Validation: 40.2% without it, 40.4% with it. Test: 41.7% without, 38.4% with.
- **Decision.** Remove it. On validation they tie and the simpler one wins ties. The higher test score is a
  bonus and was not the reason.
- **Trade-off.** The first decision, which sees only the question, does lose from this: 28.4% against 33.9% on
  validation. The complete two-step policy is what ships, and there the loss disappears.
- **Effect.** No PyTorch in the service, 207 MB of memory under load, and it fits a free 512 MB host.
- **Lesson.** Simplify when the measurement allows it.

## 8. Skip the check when the question already settles it

- **Problem.** Checking every prompt pays for three calls whenever it escalates.
- **Decision.** Two limits on the first score. Above the high one, go straight to the strong model. Below the
  low one, keep the cheap answer unchecked. A grid search on validation sets both, plus the escalation limit,
  for each spending plan.
- **Result.** At the 40% plan, 39.7% of prompts go straight to GPT-4 and 18.8% are escalated after a check.
  Cost and quality match checking everything. The benefit is speed: fewer prompts wait for two rounds.
- **Held-out check.** With the limits frozen, the 40% plan cost 38.8% on test.

## 9. Two attempts that did not help

| Validation | Gain captured |
| --- | ---: |
| One second opinion | 40.4% |
| Two second opinions | 39.2% |
| More trees | 38.9% |
| Smaller trees | 39.5% |

All rows include the embedding, so they compare with 40.4% and not with the final 40.2%. A second checker
carries information: if it were free the score would be 44.8%. It costs more than it brings.

## 10. Test on kinds of question never seen in training

- **Hypothesis.** Agreement between models is a general signal, so the check should transfer to new tasks.
- **Experiment.** Train without a whole family of tasks and test on that family.

| Family left out | Seen in training | Never seen |
| --- | ---: | ---: |
| MMLU | 23.8% | 19.9% |
| HellaSwag | 39.1% | -14.4% |
| GSM8K | 43.6% | 2.8% |
| ARC | 2.8% | -2.7% |
| Winogrande | -13.8% | -9.3% |
| MBPP code | 18.8% | 11.6% |
| Chinese tasks | 61.4% | 41.7% |

- **Also visible.** On ARC and Winogrande the router barely helps even when trained on them. They are small (294
  and 254 test prompts), so these two rows are uncertain.
- **Result.** The hypothesis was wrong. What agreement is worth depends on the kind of task.
- **Follow-up.** Adding graded examples of the new family repairs most of it: HellaSwag reaches 25% with 250
  examples and 31% with 1,000. GSM8K reaches 32% with 250. MMLU gets slightly worse.
- **Decision.** State it as a main limit, and collect feedback in the gateway so that retraining is possible.

## 11. Know when not to check

- **Experiment.** Scale the strong model's price and find the cost of keeping 95% of its quality.

| Price gap | Question only | With answer check |
| --- | ---: | ---: |
| 2x | 70.8% | 88.9% |
| 3x | 61.8% | 68.1% |
| 5x | 54.6% | 51.5% |
| 10x | 49.2% | 39.1% |
| 18x (this pair) | 46.8% | 33.5% |
| 30x | 45.6% | 30.8% |

- **Decision.** Recommend the check only when the strong model costs about five times more or beyond.

## 12. A bug: tied scores followed the file order

- **Symptom.** A neighbour model's score fell outside its own confidence interval.
- **Cause.** With 10 neighbours many prompts get the same score. Sorting kept ties in file order, and the file
  is ordered by benchmark, so one benchmark was always escalated first.
- **Fix.** Ties are put in a random but repeatable order. A test covers it.
- **Lesson.** An interval that disagrees with its own estimate means a bug, not bad luck.

## 13. A slowdown: too many threads

Two experiments running together, each using every CPU core, spent their time fighting for the cores. Limiting
each to half made them about 14 times faster. `ROUTER_THREADS` controls it.

## 14. Plain text model files instead of pickle

Loading a pickle can run hidden code. The router is saved as LightGBM text and JSON, which are safe to load and
readable in a pull request. On 300 prompts the loaded files gave the same scores as the experiment.

## 15. What the gateway does when something breaks

| Problem | Behaviour | Why |
| --- | --- | --- |
| Strong model is down | Return the cheap answer, marked `fallback`, not cached | A weaker answer beats an error |
| Cheap model is down | Use the strong model | Quality first |
| Second opinion is down | Count it as disagreement | Leans towards quality |
| Monthly budget used up | Cheap model only | Users still get an answer, and the bill almost stops |
| Too many requests, timeouts, server errors | Retry with growing, slightly random waits | Avoids everyone retrying together |

The budget is a brake, not a wall: the cheap model still costs a little, and requests already running are finished.

Prompt text is never stored, only its length, the decision and the cost. The price is that retraining needs
examples collected some other way, with the user's consent.

## 16. Plans that follow the prices

- **Problem.** The main plans were fitted when GPT-4 cost 18 times as much as the cheap model. Today two models of one
  family can differ by only 2 times. Two cheap answers then already cost as much as one strong answer, so the check cannot
  save anything.
- **Choice.** The same trained models, with thresholds fitted on validation data for gaps of 2, 3, 5, 10 and 15 times. The
  gateway computes the gap from its own price list at the start and takes the nearest set below it.
- **What came out.** Nobody told the fit when to stop checking. At a gap of 2 or 3 it checks 0 to 10% of the prompts, and at
  15 it checks half of them.
- **The price of a small gap.** On test prompts, keeping about 96% of the strong model's quality costs 39% of its price at a
  gap of 18, and 78% at a gap of 2.
- **Plans can be impossible.** At a gap of 2 the cheap model alone costs half, so there is no 40% plan. The gateway then uses
  the cheapest plan above the usual one, and refuses the others with the list of plans that exist.

Entries 1 to 16 were made with models of 2023. Entries 17 to 27 repeat the work with models of 2025. Entries 28 to 40 come from a second
look at that result, as a sceptical interviewer would take. They changed the router, so **the numbers in entries 17 to 27 belong to its first
version** and are kept in `results/models_of_2025/first_recipe/`. The README has the current ones.

## 17. Repeat everything with models of 2025

- **Problem.** "GPT-4 Turbo and Yi in late 2026?" was the best objection to this project. A method that is only shown to work
  on old models is an open question, not a result.
- **Alternatives.** Say "the method carries over" without proof. Pay for thousands of answers of current models. Or find
  recorded ones.
- **Decision.** LLMRouterBench: recorded answers, scores and token counts of 12 models of 2025. The recipe stayed the same and
  every choice was made again on training and validation questions.
- **Result.** At 24% of GPT-5's cost the router keeps 100.3% of its average quality (ten splits, 97.7% to 102.8%). A random
  mix keeps 95.7%.
- **The first idea failed.** The old router, used unchanged, was worse than random on the new models: its 40% plan cost 81% and
  kept 95.8%, where random keeps 99.5%. It had learned where GPT-4 beats Yi, and that is not where GPT-5 beats Qwen3.
- **Lesson.** The method carries over, the trained model does not. Retraining needs about 1,000 graded questions.

## 18. Clean the new data before trusting it

- **Failed calls looked like wrong answers.** 405 of 11,668 questions had a model with no output at all, scored 0. Gemini 2.5
  Pro had 195 of them and Qwen3 152. Kept in, they would teach the router that a model is bad where only a connection broke.
  They were removed for all models, so that every model is compared on the same questions.
- **Costs used two price lists.** In a few files the recorded cost did not fit the price of the other files. All costs were
  computed again: tokens times one price per model.
- **Two equal averages.** Qwen3 and Gemini both score 0.5377 on SimpleQA, which looked like a copied file. The answers differ and
  the scores agree on only 63% of the questions, so it is a coincidence.

## 19. Keep nearly identical questions in one split

- **Problem.** The first split only kept exact copies together. The new benchmarks contain questions that differ in one number or
  name. If one copy is in training and the other in test, the test measures memory.
- **Decision.** Compare questions by the groups of 4 and 5 letters they share. Above a similarity of 0.6 they form a group, and a
  group never leaves its split. 1,238 questions have such a twin and the largest group has 69.
- **Checked on the old data as well.** There 359 of 7,295 test prompts have a near-twin in training. Without them the result is
  96.2% at 38.7% instead of 96.3% at 38.8%, so the leak did not cause the result.

## 20. Report ten splits, because the first one was lucky

- **What happened.** The planned test split gave 103.3% at 23.6% of the cost. Before using this number, the whole recipe ran again
  on ten other random splits. They average 100.3%.
- **Decision.** The average is the headline. The first split stays in `results/models_of_2025/test.json`.
- **Why it moves that much.** The cheap model alone keeps between 91.8% and 97.7% depending on the split.
- **Lesson.** A 95% interval from one test set does not show how lucky the split was. Repeating the split does.

## 21. Predict the bill with trees, and read the cheap answer for it

- **Problem.** GPT-4's bill was easy to predict from the prompt (rank correlation 0.95). GPT-5 thinks before it answers, and the
  length of its thinking is hidden. The same regression reached only 0.57.
- **Result on validation questions.** Trees reach 0.65, and trees that also read the cheap answer 0.76: a long cheap answer
  usually means a long and expensive strong one. The possible gain captured went from 21.5% to 23.1%.
- **Also tried without benefit.** Words of doubt in the answer, how much of one answer is contained in the other, the length of the
  second answer, and two or three checkers. The embedding helped the question-only decision (10.6% to 20.5%) but not the one
  with the check (22.6%), so the gateway still does without it.

## 22. Compare the answer that was asked for

Models of 2025 write long texts and mark the result, as "Answer: C" or in a box. The old comparison looked at the end of the
text and often missed it. The gateway now takes the last marked answer, and the old rule only when there is none.

## 23. A pair with a check, not a choice among twelve models

- **Alternative.** Predict quality and cost of all twelve models from the question and pick the best for the money.
- **Result on the first test split.** 102.0% at 23% of the cost. The pair with a check keeps 103.3% at 23.6%, and the intervals
  overlap.
- **Decision.** Keep the pair. It is as good, and needs three models to run, pay and watch instead of twelve.

## 24. Say what the average hides

- **By kind of question.** The router is above GPT-5 on short facts, equal on exams and below it on code (80% against 89%) and
  expert questions (12% against 26%). The equal average is a sum of these.
- **By mix.** Without the fact questions the 25% plan keeps 91.8%, and the answer check adds almost nothing there.
- **New kinds of question.** Trained without a benchmark, the router is no better than random on it, except on MMLU-Pro.
- **Decision.** All three stand next to the headline in the README. Someone who uses the router has to measure it on their own
  traffic first.

## 25. A demo page that needs no key

- **Problem.** The live page needs a provider key with a small free limit. A visitor without a key would have seen an empty
  dashboard.
- **Alternatives.** Open the key to everyone (one visitor can use up the day), or show a video (proves nothing).
- **Decision.** Twelve recorded test questions run through the real gateway code. Only the calls to the models are replaced by
  recorded answers, so the decision and the bill are computed when the visitor moves the slider. The examples include four
  mistakes. Visitors also share a few live questions a day.

## 26. The live models have too small a price gap for a check

- **Experiment.** 380 questions to models that Groq offers for free. gpt-oss-20b gets 63.9% right and gpt-oss-120b 73.2%, for twice
  the price.
- **Result.** A check would cost 132% of simply asking the strong model. Without a check, the 60% plan keeps 94.2% at 69% of the
  cost, 2 points more than random (-1.5 to 5.2). That is no proof of a gain.
- **Decision.** The gateway reads the price gap and turns the check off for this pair, and the page says so. The README does not
  claim a saving here.
- **Limit of the test.** Ten questions shared a request because of the free limit, which makes the answers noisy: the same small model
  scored 63.9% and 54.7% on two tries. The run stopped at 380 of 400 questions when the daily limit was reached.

## 27. Close the gap on code, and leave the one on expert questions to the user

- **Problem.** The 25% plan gets 80% of the programming tasks right, GPT-5 89%. The plan buys the best gain per dollar, and code is expensive,
  so it saves there. The weakness was known from the test results before this experiment.
- **Idea.** Recognise the kind of question from its words and send that kind straight to GPT-5. The benchmark's name and its instructions
  are not used, because real requests have neither.
- **Not tuned.** One small model (TF-IDF and logistic regression), the usual limits for everything else, and the same ten splits as before.

| Average of ten splits | Cost | Quality kept | Code | Humanity's Last Exam |
| --- | ---: | ---: | ---: | ---: |
| 25% plan | 24.3% | 100.3% | 80.1% | 11.8% |
| Code to GPT-5 | 29.4% | 101.6% | 89.1% | 11.8% |
| A usual plan for about the same money | 28.3% | 101.1% | 82.4% | 12.8% |
| Code and expert to GPT-5 | 70.2% | 105.4% | 89.1% | 24.3% |
| A usual plan for about the same money | 67.2% | 104.8% | 88.9% | 21.3% |

- **Result for code.** The gap is gone for 5 points of cost. It finds every programming task, and 99% of what it calls code is code. Spending the
  same money without the rule closes only a quarter of the gap.
- **Result for expert questions.** It works, but costs 46 points. These questions make up 47% of GPT-5's bill, and GPT-5 gets 26% of
  the hardest ones right. The rule is hardly better than a larger plan, so the honest answer is "this costs money".
- **Decision.** A setting, `ALWAYS_STRONG`, for `code`, `expert` or both. It is off by default, so that the plan's cost stays what its name says.
- **Limit.** The programming tasks are contest problems, which are easy to recognise. Everyday code requests were not tested.

## 28. Test every question once, with every choice made inside

- **Problem.** Entry 20 reported the average, the lowest and the highest of ten random splits. Ten splits share many of their test questions, so
  that range is no confidence interval. And the 25% plan had been picked on one validation part.
- **Alternatives.** More random splits (the same questions again and again), or one larger test part (less to learn from).
- **Decision.** Nested cross-validation. Five parts, each tested once by a router that trained, chose its settings and set its limits on the other
  four. Four rounds with other divisions. Near-twins always stay together, and the 95% interval draws whole groups of twins again, 2,000 times.
- **Result.** The first version keeps 99.5% of GPT-5's quality at 24.9% of its cost, not the 100.3% of entry 20.
- **When the plan is chosen inside as well,** the cheapest one that matches GPT-5 on validation, the current router keeps 100.2% (98.9 to 101.5) at
  22.5%. The choice jumps between 10% and 40%, so a user should take a plan with some margin.
- **What is still not blind.** I found the two improvements below by looking at the training and validation questions of the first split. Each fold
  chooses among 21 recipes without its own test questions, but the list of recipes comes from me. The 2,297 test questions of the first split were
  never looked at for this. There the router went from 103.3% at 23.6% of the cost to 104.4% at 21.2%.
- **Lesson.** Ask of every interval which luck it contains, and which it leaves out.

## 29. Smaller trees, because the large ones learned by heart

- **Problem.** The tree settings were copied from the 2023 data, which has more than three times as many questions.
- **Evidence.** With 400 trees of 31 leaves the router captures 68% of the possible gain on the questions it was trained on, and 24% on validation
  questions. More trees push the first number up and the second down. That is memory.

![Learned or remembered](results/figures/learned_or_remembered.png)

- **Decision.** 200 trees with 7 leaves: 41% on training questions, 25% on validation questions.
- **Alternatives.** Fewer large trees (100 with 31 leaves) reach 26% on this validation part, so the gain comes from stopping earlier and not from a
  magic setting. Over all folds, 18 of 20 chose the 7 leaves.
- **Effect.** Together with entry 30, 1.4 points more quality for the same money (95% interval 1.0 to 1.8).
- **Lesson.** Settings are part of what was learned from the old data. Moving to new data means choosing them again.

## 30. Ask for a second opinion only on multiple choice

- **Problem.** On the 2023 data the second opinion was a clear win, so the 2025 version took it over. Nobody had asked whether it still helps.
- **Test on validation questions.** Always asking captures 24.7% of the possible gain, never asking 24.9%. Asking only on multiple choice gives 25.5%.
- **Why.** Comparing "C" with "C" is exact. Comparing two free texts by their shared words is noise, and the second model is paid each time.
- **Decision.** The gateway asks the second model only if the prompt lists options. For other prompts the trees get a blank, which LightGBM can handle.
- **Effect.** 0.6 points better than always asking for the same money (0.4 to 0.8). All 20 folds chose it. Free-text requests also need one call less.
- **Limit.** Two texts could be compared better, by a language model or by embeddings. The first costs another call. The second was not tested.

## 31. Compare with the simplest rule that works, not only with chance

- **Problem.** A table with one average per benchmark was already in the result files, and it was good: 23.1% of the possible gain, against 32.2% for
  the router. The README didn't mention it.
- **Why it matters.** If the router only learns "facts to the cheap model, science to the strong one", nobody needs trees.
- **Test.** A small text classifier guesses the benchmark from the words, and a table gives the average gain for the average bill. For the same money it
  keeps 98.3%. The router keeps 2.5 points more (1.9 to 3.1). With the true name of the benchmark, which real requests don't have, the table keeps
  98.9%, still 2.0 points less (1.4 to 2.6).
- **Where the rest comes from.** The router without the cheap answer keeps 98.7%, hardly more than the table. Reading the answer brings 2.1 points.
- **Decision.** The table stands next to the headline. It is also what I would build first in a company: little work, and more than half of the way.

## 32. Show what other mixes of questions do to the number

- **Problem.** 38% of the questions are SimpleQA, where the cheap model beats GPT-5. The size of a benchmark is an accident and not a fact about users.
- **Test.** The same routers, scored with every benchmark counting the same: 95.5% (93.5 to 97.5) at 25.5% of the cost. A random mix keeps 90.2%.
  Matching GPT-5 then takes 78% of its cost. In 10,000 random mixes the middle result is 95.5%, better than random in all of them and equal to GPT-5
  in 7%.
- **Compared with published work.** The [paper behind the data](https://arxiv.org/abs/2601.07206) counts every dataset the same and reports savings of
  up to 31.7% for the best routers. By that way of counting this router saves about 22%. The sets of datasets differ, so the two numbers can't be set
  side by side, but they are of the same size.
- **Decision.** The headline says "average quality" and the README shows both ways of counting under it.

## 33. Choose the plan by the price of a mistake

- **Question.** 10%, 25% or 40%? "Match GPT-5" is one goal, but a company has another one: is one more right answer worth the money?
- **Result.** From Qwen3 alone to the 25% plan, each additional right answer costs 14 cents. The step from 10% to 25% costs 20 cents each, from 25% to
  40% 34 cents, from 40% to 50% 57 cents. Always asking GPT-5 instead of Qwen3 costs 70 cents each.
- **Use.** If a wrong answer costs the company 25 cents of support time, the 25% plan is right and the 40% plan is not.

## 34. An empty answer is not an answer

- **Problem.** Found while reading the code again. A thinking model can use up its tokens and send back an empty text, and a long answer can be cut off.
  The gateway returned both as complete, with the finish reason "stop".
- **Decision.** An empty cheap answer goes to the strong model. If the strong one is empty, the cheap answer is returned and marked as `fallback`. The real
  finish reason is passed on, so that an app can see a cut-off answer. Each case has a test.

## 35. Check the judge

- **Problem.** For 62% of the questions (SimpleQA, Humanity's Last Exam, Arena-Hard) a judge model decided what is right, not a comparison with a key. If it liked
  one model's style, the headline would be wrong. SimpleQA matters most, because there the cheap model wins.
- **Alternatives.** A second judge costs money, and it is a model again. Reading a sample by hand finds large errors, but no small preference.
- **Test.** Grade all 4,291 facts by the text: does the answer contain the known answer? This is stricter, because "7" and "seven" don't match, but it can't have a favourite.
- **Result.** By the text Qwen3 has 46% and GPT-5 39%, by the judge 54% and 48%. So the cheap model's lead is real, it is even a little larger. With these grades the
  router keeps 100.6% at the same cost, and a random mix 95.3%.
- **Limit.** The other two benchmarks can't be checked this way.

## 36. Tried in the second look, and left out

All on training and validation questions, and none of them gave a clear gain: the guessed kind as an extra feature, embeddings, the overlap of the two
answers, words of the question, topics, a third model's opinion, and a better way to count the options. Taking the list of failed calls differently doesn't
change the result either: 100.5% at 24.0% if only failures of the router's own three models are removed, 100.0% at 25.9% if every failed call
counts as a wrong answer (one round of five folds, where the usual rule gives 100.8% at 25.2%).

## 37. Look at single answers, not only at the average

- **Question.** "Suppose 2% of the critical answers get worse. Is it still a success?" The average can't answer that.
- **Result, 25% plan.** GPT-5 is better on 15.4% of all questions, equal on 73.2% and worse on 11.5%. The router returns a worse answer than GPT-5 on 9.4% of the questions and
  a better one on 9.9%. The two cancel out in "100.9%".
- **Precision and recall look bad, and that is fine.** 21% of the questions sent to GPT-5 get a better answer there, and 39% of the questions where it is better are sent. Never
  sending would be "right" on 85% of the questions, the router's decisions are right on 68%. Judged by accuracy the useless rule wins. The reason: a cheap question
  is worth sending even at a small chance, and an expensive one often is not worth it at a good chance.
- **Calibration is what counts.** In ten groups by expected gain, the promise and the real gain differ by 0.7 points on average.

![Calibration](results/figures/calibration.png)

- **Decision.** The harm stands in the README. For critical requests an app can now ask for the model `strong`. Then no cheap answer comes back, not when the budget is used up and
  not when GPT-5 is down. An error is better there than a silent change of model.

## 38. Stream only what is certain

- **Problem.** "Works with every OpenAI client" was not true while `stream=True` was refused.
- **Alternatives.** Show the cheap answer at once and replace it after the check. Users would see an answer change under their eyes. Or cut a finished answer into pieces, which only
  looks like streaming.
- **Decision.** Pieces are passed on as soon as the returned model is certain: from the question alone, or after the check when the strong model takes over. A cheap answer that must be
  checked comes in one piece.
- **Failures.** Before the first piece another model can still take over. After it, the stream ends with an error, because a second model would not continue the first one's sentence.
  If the user hangs up, the answer is still finished, so that its cost is counted.
- **Checked** with the official `openai` client against live models on Groq: 94 pieces, the first after 0.85 of 0.95 seconds.

## 39. A key for each user

- **Problem.** One shared key can't be taken away from one person, and one person could use up everybody's budget.
- **Decision.** `USER_KEYS` holds a name, a key and an optional monthly budget for each user. Keys are compared in constant time, and only the name is stored. The rate limit counts by
  name, which also solves the problem that all callers behind one proxy shared a limit.
- **Alternatives.** Keys in a database with a page to manage them, or signed tokens (JWT). Both are right for hundreds of users and too much for ten.

## 40. Fix the versions

`pyproject.toml` only names the lowest versions. A rebuild next month could take a newer LightGBM and give other numbers, or break the live page. `constraints.txt` holds the exact versions
behind the results, and the Docker image uses them. A fresh environment was built from it to check.
