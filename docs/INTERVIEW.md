# Interview pack

Every number here comes from `results/`. Say only what you can defend. If you have not deployed it yet, say
"it runs locally and is ready to deploy". Say "I built this with an AI assistant and can explain every
decision" if asked. Then show it.

## Level 1: tell the story

### 30 seconds

> Companies send every request to an expensive language model, though a cheap one is often enough. I built a
> gateway that tries to spend only where it matters. It checks the cheap model's answer, asks a second small model
> whether it agrees, and pays for the strong model only when the expected gain is worth its price. On recorded answers
> of 2025 models to about 11,000 benchmark questions, it matched GPT-5's average quality at about a quarter of its cost.
> GPT-5 stays better on code and expert questions, and I can show you by how much.

### 1 minute

Add:

> The interesting part was what did not work. Predicting from the question alone hit a ceiling whichever model I
> used, so I stopped tuning and looked for new information: the cheap answer itself. I also tested a rule with no
> machine learning, "escalate the cheapest prompts first". It explained two thirds of my first improvement, so I
> report it next to my results. Then I repeated everything with GPT-5 and Qwen3. My old router was worse than random on
> them, so I learned that the method carries over but the trained model has to be retrained.

### 3 minutes

1. **Problem (20 s).** GPT-4 helped on only 22% of prompts but cost 18 times more.
2. **Data (30 s).** RouterBench: 36,497 prompts with stored replies and costs. GPT-4's maths score looked wrong at
   66%. The grades were noisy. I graded 7,450 prompts again and it became 96%.
3. **First models (30 s).** TF-IDF, embeddings, nearest neighbours and LightGBM all landed in the same place.
   Dividing by predicted cost was the real jump, from 4% to 33% of the possible gain.
4. **Answer check (40 s).** Reading the cheap reply and a second opinion raised it to 42%. I removed the embedding
   model because validation showed it added nothing.
5. **Fixed settings (20 s).** Thresholds chosen on validation, then frozen. Planned 40% cost, got 38.8%, kept 96.3%.
6. **New models (40 s).** I repeated it on recorded answers of GPT-5 and Qwen3. The first test split gave 103%. I ran ten
   more splits and the average was 100.3% at 24% of the cost, so that is the number I report.
7. **Limits (30 s).** It is weaker than GPT-5 on code and expert questions. It gives no gain on kinds of question it was not
   trained on. The check does not pay when the price gap is under about five times.

### 5 minutes

Use the 3-minute version, then draw the diagram from the README and walk one request through it:

1. The request arrives. Access key, rate limit, cache and budget are checked.
2. Decision 1 reads 10 numbers from the prompt and divides expected gain by expected cost.
3. In the middle zone, the cheap and second models are called at the same time.
4. Decision 2 reads 16 numbers, including whether the two answers agree.
5. The answer returns with the model used, the reason and the cost. The prompt itself is never stored.

## Level 2: fundamentals

**What is a cascade, and how is it different from routing?**
Routing picks one model before calling anything. A cascade calls a cheap one first and may then call a stronger
one. This project does both: clear cases are routed and uncertain ones go through the cascade.

**Why split into train, validation and test?**
Train to learn, validation to choose between options, test once to report. If you choose on test, the reported score
is too optimistic.

**How does gradient boosting work?**
Small trees are added one after another. Each fits the remaining error of the sum so far, scaled by a learning rate.

**What does TF-IDF do?**
It weights a word by how often it appears in this text and how rare it is elsewhere.

**What is a bootstrap interval?**
Resample the test set with replacement many times, recompute the metric, and take the middle 95%.

**What is a paired comparison and why use one?**
Both routers are scored on the same resampled prompts and the difference is kept. Prompt difficulty cancels out, so
the interval of the difference is tighter than comparing two separate intervals.

## Level 3: implementation

**How do you compute the cost curve quickly?**
Sort by score once, then take cumulative sums of the extra quality and extra cost. It is O(n log n). Testing each
threshold separately would be O(n²).

**What bug did you hit there?**
Ties. Sorting kept tied prompts in file order, and the file is grouped by benchmark. The clue was an estimate that lay
outside its own interval. Now ties are shuffled with a fixed seed.

**How do you compare two free-text answers?**
Letters and numbers must match. For other text, word overlap (Jaccard). It is crude: "yes, it is" and "correct" would
not match. Embedding similarity is an alternative I did not test.

**How do you predict cost before the reply exists?**
Ridge regression on log cost from the prompt's features. Only the ranking matters, and its rank correlation with real
cost is 0.95 for GPT-4. For GPT-5 it was only 0.57, because the hidden thinking makes the length hard to guess. Trees that
also read the cheap answer reach 0.76.

**What happens if the strong model is down?**
Two retries with growing random waits, then the cheap answer is returned, marked as a fallback and not cached.

**Why is the model file text and not a pickle?**
Loading a pickle can run code. Text is safe, and a reviewer can read the change.

**Why SQLite?**
One process and low volume. It is one file with no server. For several processes I would move to Postgres, and keep
the rate limit and cache in Redis.

**Is the API safe to expose?**
There is an access key, a rate limit and a hard monthly budget, and prompts are not stored. Missing: separate keys per
user and per-user budgets.

## Level 4: go deeper

**What if the models change?**
Both decisions must be retrained, because the target is the gap between two specific models. I measured it: the router
trained on GPT-4 and Yi was worse than random on GPT-5 and Qwen3. Its 40% plan cost 81% and kept 95.8%, where random keeps
99.5%. Retraining worked with about 1,000 graded questions, which is about $29 of GPT-5 answers.

**Real traffic has no correct answers. How do you get labels?**
User feedback, checks that need no human (does the code run, is the JSON valid), a strong model as judge on a sample
verified by people, and a small random share always sent to both models.

**Why must that share be random?**
If you only learn from prompts the router chose to escalate, you never see its mistakes on the others. That is
selection bias.

**How would you handle streaming?**
Direct requests can stream. Checked ones cannot, because the check needs the full cheap answer. Offer streaming only for
direct routes, or show the cheap answer and replace it, which is confusing for users.

**What does this do to response time?**
A kept answer waits for the slower of two small models. An escalated one waits for two rounds. 40% of prompts skip
straight to the strong model at the 40% plan, partly for this reason. I have not measured it with real models at scale.

**How would you roll it out?**
Shadow mode first: decide but still return the strong answer, and compare. Then 5% of traffic, watch quality and cost, and
increase. Keep a switch back to strong only.

**Why not let a language model decide the route?**
It adds a paid call and delay to every request. LightGBM takes about 2.5 ms and costs nothing.

**How does this compare with published work?**
RouterBench gives the data. "The Routing Plateau" finds that question-only routers reach similar scores, and I saw the
same. I do not claim to beat published routers, because my setup and repaired labels differ.

## Level 5: attack your own project

Practise these out loud. Each has the trap and a strong answer.

**"The same quality as GPT-5 for a quarter of the money? What's the catch?"**
It is an average over a mix of benchmarks. The router is above GPT-5 on short facts, where Qwen3 is simply better, equal on
exam questions, and below it on code (80% against 89%) and expert questions (12% against 26%). Without the fact questions
the same plan keeps 92%. So the number depends on the traffic, and I would measure yours first.

**"You knew it was worse on code. Why didn't you fix it?"**
I did. A small model recognises programming tasks from their words and sends them straight to GPT-5. Code went from 80% to 89%, the same as
GPT-5, and the total cost from 24% to 29%. It is one setting. *Push: and expert questions?* The same rule takes them from 12% to 24%, against 26% for GPT-5,
but the cost rises to 70%, because these questions are half of GPT-5's bill. That is a price and not a bug, so the user decides.
*Push: did you tune this on the test set?* I knew the weakness from the test, and I say so. The rule itself had nothing to tune, and
I ran it once on the same ten splits.

**"How do you know that you didn't just get a lucky test set?"**
I did get one. The planned split gave 103.3%. Ten other random splits gave 100.3% on average, between 97.7% and 102.8%. I report
the average.

**"How can a router beat the strong model?"**
Only where the cheap model knows things the strong one does not. On SimpleQA, Qwen3 gets 55% right and GPT-5 48%. A router that
keeps those answers can end above GPT-5.

**"Could test questions have leaked into training?"**
Exact copies always shared a split. For the 2025 data I also grouped questions that differ in only a few words, 1,238 of them. On
the older data, removing near-twins from the test changes 96.3% to 96.2%.

**"What mistake did you find in the data?"**
Two. RouterBench had noisy maths grades, so GPT-4 looked like 66% instead of 96%. And in the 2025 data, calls that had failed were
counted as wrong answers. I removed those 405 questions for every model.

**"So a dumb rule gets most of it?"**
A rule that escalates the cheapest prompts first gets 23% of the possible gain. The final router gets 42%. That
rule is part of my report because it shows what the learned part adds.

**"58% of your prompts still go to GPT-4. That isn't saving."**
Saving is measured in dollars. They are the short prompts, so the bill is 39%.

**"You picked the no-embedding version because it scored higher on test, didn't you?"**
No. On validation it scored 40.2% against 40.4%. I took the simpler one on that tie. I also report both on test.

**"You changed the labels until the results looked good."**
The new labels come from the dataset's official answers, by a rule applied to all models. It moved Mistral-7B down slightly. With
the original noisy labels for training the result was 31.1% against 32.8%, so the conclusion does not depend on it.

**"You added a second opinion from a model that is wrong 70% of the time?"**
It is evidence, not the answer. The trained check decides how much it is worth, and it raised gain captured from 35.6% to
38.4%. The intervals overlap, so I would call the step from agreement alone modest.

**"Did you call GPT-5 yourself?"**
No. The answers, grades and token counts come from a public benchmark. That made a large, repeatable test possible for free. Live, I
use open models on Groq.

**"So how much does it save live?"**
With the free pair I use, almost nothing I can prove. The strong model costs only twice as much there, so checking an answer costs more
than it saves, and the gateway switches the check off by itself. On 380 questions it was 2 points better than random, with an
interval from -1.5 to 5.2. The saving needs a wide price gap: GPT-5 costs 40 times as much as Qwen3.

**"Why not choose the best of many models for each question?"**
I tried twelve. From the question alone it kept 102.0% at 23% of the cost, and the pair with a check 103.3% on the same questions.
The intervals overlap, so I kept the simpler one.

**"Would you use this at our company?"**
Only if the strong model costs at least five times more, there are graded examples of your traffic, and errors from the
cheap model are acceptable. Otherwise start with caching and one well-chosen cheaper model.

## Questions you should be ready to answer "I don't know, here is how I'd find out"

- Would token probabilities beat the second opinion?
- How much do users notice the extra waiting?
- How often must it be retrained?
