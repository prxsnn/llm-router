# Interview guide

Read parts 1 to 4 until you can say them without looking. Then cover the answers in part 5 and practise out loud, and do the three exercises in part 9. Say only what you can defend. If someone
asks, say "I built this with an AI assistant, which wrote most of the code, and I can explain every decision". Then show it.

Every number here comes from `results/`. More detail is in [`EVALUATION.md`](EVALUATION.md) and [`DECISIONS.md`](../DECISIONS.md).

## 1. The idea in one picture

A clinic has a junior doctor who costs 1 and a specialist who costs 40. The junior sees most patients first. Then somebody has to decide: is this
answer good enough, or is the specialist worth the money here? **That somebody is my router.**

```mermaid
flowchart LR
    Q[A question] --> J[Qwen3, cheap<br/>answers first]
    J --> D{How much would GPT-5 add,<br/>per dollar?}
    D -->|little| K[Keep the cheap answer]
    D -->|a lot| S[Ask GPT-5]
```

For 1,000 questions:

| | Right answers | Bill |
| --- | ---: | ---: |
| Qwen3 for everything | 568 | $0.70 |
| **The router, 25% plan** | **613** | **$7.15** |
| GPT-5 for everything | 608 | $28.53 |

## 2. Two minutes, spoken

> Companies send every request to an expensive language model, although a cheap one is often good enough. I built a gateway that speaks the usual
> chat API and decides for each request whether the expensive model is worth its price.
>
> It works in two steps. The cheap model answers first. Then a small tree model looks at simple facts about the question and the answer, and estimates how
> many right answers GPT-5 would add per dollar. On multiple choice it also asks a second cheap model if it picks the same option. Only the best deals go to GPT-5.
>
> To test it I used 11,263 public benchmark questions with recorded answers of GPT-5 and Qwen3. Every question was tested by a router that had never seen it. It kept
> 100.9% of GPT-5's average quality, with an interval of 99.6 to 102.2, for a quarter of the cost. Spending the same money at random keeps 95%.
>
> I also looked for what the average hides. GPT-5 stays better on code and on expert questions. And if every benchmark counts the same, my number is 95.5%, because more than a third of my
> questions are short facts where the cheap model is simply better. So for a company I would first measure on their own requests.
>
> The part I learned most from was a failure. My first version looked perfect, until I tested it the way a sceptic would.

If they say "tell me about that failure", go to part 4.

**In 20 seconds:** "I built a gateway that lets a cheap language model answer first and pays for GPT-5 only when that is worth its price. On 11,000 benchmark questions it matched GPT-5's
average quality at a quarter of the cost. It is weaker on code and expert questions, and I can show you by how much."

## 3. Six numbers to know by heart

| Number | What it means |
| --- | --- |
| **100.9% at 25.0%** (99.6 to 102.2) | Quality kept and cost, both compared with always asking GPT-5 |
| **95.0%** | A random mix for the same money. My router is 5.9 points better |
| **98.3%** | A table that only guesses the kind of question. My router is 2.5 points better |
| **95.5%** (93.5 to 97.5) | My router when every benchmark counts the same |
| **84% against 89%** and **13% against 26%** | Router against GPT-5 on code, and on Humanity's Last Exam |
| **9.4% worse, 9.9% better** | Single answers compared with GPT-5's. The average hides both |

![What each step adds](../results/figures/same_money.png)

**Don't say:** "better than GPT-5" (the interval includes 100%), "saves 75% in production" (never measured with real users), "24%, ten splits, 100.3%" (the first version, replaced).

## 4. The failure story

> **What happened.** My first 2025 version reported 100.3% of GPT-5's quality at 24% of the cost, as the average of ten random splits. I was happy with it.
>
> **What made me suspicious.** I asked what an interviewer would ask. Ten random splits share most of their questions, so is the spread between them really a confidence interval? No. And I had
> copied two things from my older project without testing them again: the size of the trees, and the second opinion.
>
> **What I found.** I compared the score on training questions with the score on new ones. It was 68% against 24%. The trees knew their questions by heart. And the second opinion, for which I paid
> every time, was no better than none.
>
> **What I did.** I built a stricter test: every question is tested exactly once, by a router that chose its settings without it. There my first version kept 99.5%. Then I made the trees smaller,
> and asked for the second opinion only on multiple choice, where comparing two answers is exact. That gave 100.9% for the same money.
>
> **What I learned.** Settings are part of what a model learned from old data. When the data changes, choose them again. And test your own result like somebody who doesn't believe it.

![Learned or remembered](../results/figures/learned_or_remembered.png)

Read the picture like this: grey is an exam with questions the student has already seen, blue an exam with new ones. Left, more training makes only the grey line better.

---

## 5. Evaluation questions

These come first, because they are asked most. Each has the short answer, and what they may ask next.

**1. How did you evaluate it?**
"I measure how much of GPT-5's quality is left at a given cost. I compare with others who spend exactly the same money: a random mix, and a simple table that guesses the kind of question. Every question is tested once,
by a router that never saw it. The interval comes from drawing the questions again 2,000 times."
*Next: why is one number not enough?* "Always GPT-5 wins on quality and always Qwen3 wins on cost. Only the two together say something."

**2. How did you split the data?**
"Five parts. Four to learn and to choose, one to test, and that for each of the five parts. Then the whole thing four times with other divisions, and the average. The split is made inside each benchmark, so all parts have the same mix."
*Next: what is nested about it?* "The choices are inside too. The size of the trees, when to ask for a second opinion, and the limits are chosen again for every test part, without looking at it. If I chose them once on everything, the
test questions would have helped me."

```mermaid
flowchart TD
    A["Round 1, part 1 is the test"] --> B["Parts 2 to 5: train, choose tree size and rule, set the limits"]
    B --> C["Score part 1 once"]
    C --> D["Then part 2 is the test, and everything is chosen again"]
```

**3. Could there be leakage?**
"I looked for four kinds. **Copies:** 1,238 questions have a nearly identical twin, for example the same text with another number. Twins always stay in one part. Between two benchmarks I found only 3 pairs. **Choices:** nested, as above. **The bill:** nobody knows GPT-5's bill before it answers, so I
predict it and never use the true one. **The benchmark's name:** the router never sees it."
*Next: how did you find the twins?* "I compare the groups of 4 and 5 letters that two questions share. Above 0.6 similarity they count as twins. If A is like B and B is like C, all three stay together."
*Next: do you know what a leak would look like?* "Yes. On the older data I trained on the test part on purpose. The result went from 96.3% to 97.4%."

**4. Is there anything that is still not blind?**
"Yes, one thing. Each part chooses among 21 settings, but I wrote that list after looking at 80% of the questions. So I checked the other 20%, which I had not looked at. There the new version is also better: 104.4% at 21% of the cost, before it was 103.3% at 24%."

**5. What does the interval mean? And what does it not contain?**
"It says how far the result can move only because I happened to have these questions and not others of the same kind. I draw whole groups of twins, because twins are not independent. It does not contain two kinds of luck: another mix of questions, and
another try of the models, because I only have one recorded answer per question."
*Next: so is it better than GPT-5?* "No, I say it matches. The interval includes 100%."

**6. How can it reach more than 100%?**
"Qwen3 knows some facts that GPT-5 doesn't. On short fact questions it gets 54% right and GPT-5 48%. A router that keeps those answers and asks GPT-5 elsewhere can end above both."

**7. That sounds like your benchmark mix makes you look good.**
"It does, and I measured how much. 38% of the questions are those facts. If every benchmark counts the same, I keep 95.5%, and matching GPT-5 takes 78% of its cost, so I save 22% and not 75%. I also tried 10,000 random mixes. The router beats a random mix in all of
them, but equals GPT-5 in only 7%."
*Next: which number is right?* "Neither. They answer different questions. The right one is the mix of your own traffic."

![Other mixes](../results/figures/other_mixes.png)

**8. What is your baseline?**
"Four of them: the cheap model alone 93.5%, a random mix 95.0%, a table by guessed kind 98.3%, and my own router without looking at the answer 98.7%. All with the same money. The most important one is the table, because it is the first thing a sceptic would build."
*Next: only 2.5 points better than a table?* "Yes. The step from random to the table is 3.3 points and from the table to the router 2.5. In money: the table reaches GPT-5's quality at 39% of its cost, the router at about 20%. If a company
has no graded examples, I would start with the table."

**9. Why not accuracy, F1 or AUC?**
"They count every question the same, and here one question costs a hundred times more than another. I calculated them, and they mislead. GPT-5 is really better on only 15% of the questions. So a router that never sends anything has 85% accuracy, and mine has 68%. My precision is 21% and my recall
39%, and still I match GPT-5 for a quarter of the money. A cheap question is worth sending even at a small chance."
*Next: then what do you use to compare two routers?* "The share of the possible gain: the area between my curve and the random line, divided by the same area for a perfect router."
*Next: is it calibrated?* "Yes. I sorted the questions into ten groups by the gain the router promises. The real gain differs by 0.7 points on average. So it is unsure about one question and right about a thousand, like an insurance."

![Calibration](../results/figures/calibration.png)

**10. Who says that an answer is right?**
"The data set. Exams have a key and code is run. But for 62% of the questions a judge model decided, and a judge can have a favourite. So I graded the largest part, 4,291 facts, again without one: an answer counts if it contains the known answer.
That is stricter, but it can't like a style. The result stayed: 100.6% for the router, 95.3% for a random mix."
*Next: and the rest?* "Expert and open questions I couldn't check like that. I would grade 100 by hand and compare with the judge."
*Next: did you ever find wrong grades?* "Yes. In the older data GPT-4 had 66% on school maths, far too low. I read the answers, found partial grades like 0.75, and graded 7,450 prompts again. It became 96%."

**11. Did you test on unseen kinds of question?**
"Yes, and it is a weakness. I left out one benchmark at a time. Only on MMLU-Pro a proven gain stayed, 2.7 points over random. So a new kind of traffic needs graded examples. With 1,000 I got close to the full result, that is about $29 of GPT-5 answers."

**12. How do you know that it still works next month?**
"I don't, so I would watch three things: the share of requests sent to GPT-5, the real bill against the planned one, and a small random share that goes to both models and is graded. Random is important. If I only grade what the router sent up, I never see the
mistakes it kept."

**13. How would you test it with real users?**
"First in the shadow: decide, but still return GPT-5's answer, and compare. Then 5% of the traffic, with a switch to turn it off. Then more. I would fix before the start what counts as a success, for example not more than 1 point worse for half of the bill."

**14. How many questions do you need to prove a difference?**
"It depends on the size of the difference. With 380 questions on live models I saw 2.5 points, and the interval was -0.3 to 5.5, so nothing was proven. With 11,263 I can see a difference of half a point, because both routers are compared on the same questions."

**15. What did you do with failed calls?**
"405 questions had a model whose call had failed, and the data counted that as a wrong answer. I removed them for all models. Then I checked if this rule makes my result: with all of them counted as wrong it is 100.0% at 26% instead of 100.8% at 25%."

---

**16. Your router saves 75%, but 2% of the critical medical answers become wrong. Is it a success?**
"No. The money saved on small talk doesn't pay for a wrong dose. And my average would hide it: on my data 9.4% of the answers are worse than GPT-5's and 9.9% are better, and that looks like 'equal'. So I would change the goal. Not 'best average for the money', but 'lowest cost, as long as the critical group gets no
worse'. In my gateway the app can ask for the model `strong`. Then a cheap answer can never come back. If GPT-5 is down, the app gets an error and not a silent replacement."
*Next: how would you prove that the critical group is safe?* "With its own test. If I grade 3,000 critical answers and find no harm, the true rate is below about 0.1%. That is the rule of three: 3 divided by the number of tests. And GPT-5 is not perfect either, so a person has to look at such answers."

**17. Models answer differently each time. How do you handle that?**
"The data has one answer per question, so this luck is not in my interval, and I say so. I saw how large it can be on my live test: the same small model got 63.9% on one try and 54.7% on another. To do it right, I would ask each question three to five times and draw the answers again as well."

**18. Does "25% of the cost" include everything?**
"It is dollars per question, compared with GPT-5 for everything. It includes the cheap answer, also when it is thrown away, the second opinion, and the hidden thinking of GPT-5, all from the recorded token counts times the list prices. The router itself runs on a normal processor in about 2 to 3 milliseconds. Not included are
retries, discounts for cached or batched requests, and the server."

**19. Is this classification, regression or ranking?**
"I predict a number, so it is regression: how much GPT-5 adds, and what it charges. Then I use the numbers to rank: which questions give the most per dollar? A classifier with the labels 'cheap is enough' and 'needs GPT-5' would be simpler, but it treats a one-cent question like a one-dollar question."
*Next: what do you optimise?* "The most right answers for a fixed budget. In formulas: maximise the sum of quality with the sum of cost at most B. That is the knapsack problem, and sorting by gain per dollar is its classic solution."

**20. Could your correction of the maths grades change which model is best?**
"Not overall: all seven models keep their order. On maths alone, GPT-3.5 and Claude Instant change places. And GPT-4's lead over Yi on maths grows from 11 points to 27. That lead is what a router learns from, so with the old grades it would have learned the wrong value of GPT-4."

---

## 6. Attacks on the project

**"What's the catch?"**
"It is an average over benchmarks. On code the router has 84% and GPT-5 89%. On Humanity's Last Exam it is 13% against 26%. So for a company that only writes code, this plan is a step down."

**"You knew it was worse on code. Why didn't you fix it?"**
"I did. One setting recognises programming tasks from their words and sends them straight to GPT-5. Code is then as good as with GPT-5, 89.1%, and the cost goes from 24.5% to 27.6%."
*Next: and the expert questions?* "The same trick takes the cost to 68.5%, because GPT-5 thinks longest there and still gets three of four wrong. That is a price, not a bug, so the user decides."

**"Is Qwen3 just trained on your benchmark?"**
"I can't rule it out. Its own model card shows SimpleQA going from 12% to 54% between two versions. That is why I show the result where every benchmark counts the same. There this benchmark weighs one eighth."

**"Did you call GPT-5 yourself?"**
"No. The answers, grades and token counts come from a public data set. That made a test with 11,000 questions possible for free, and everybody can repeat it. The live demo uses open models on Groq."

**"So how much does it save live?"**
"With the free pair, nothing that I can prove. The strong model costs only twice as much there. The method needs a wide price gap: GPT-5 costs 40 times as much as Qwen3. The gateway reads the prices at the start and stops checking when that can't pay."

**"Why not simply use the best cheap model for everything?"**
"That is Qwen3 alone: 93.5% for 2.4% of the cost. For many companies that is the right choice, and I would say so. The question is what a mistake costs. Up to my 25% plan, each additional right answer costs 14 cents. Always asking GPT-5 costs 70 cents for each. If a mistake costs you
one cent, stay with the cheap model. If it costs a dollar, don't."

**"Why not let a language model decide?"**
"It adds a paid call and a wait to every request. My trees take 2 to 3 milliseconds and cost nothing."

**"Why not choose the best of many models?"**
"I tried twelve. From the question alone it kept 101.8% at 25% of the cost, and my pair 104.4% at 21% on the same test questions. The pair is simpler to run and to pay."

**"How does it compare with published routers?"**
"The paper behind the data reports up to 31.7% saving for the best routers, with every data set counting the same. Counted that way mine saves about 22%. The data sets differ, so I don't claim more or less. The same paper finds that simple routers do as well as complicated ones,
and that much of the gain may come from knowing the kind of question. I saw the same."

**"You changed the labels until the results looked good."**
"The new labels come from the official answers, with one rule for all models. One model even became slightly worse. With the old labels the result was 31.1% of the possible gain, with the new ones 32.8%, so the conclusion doesn't depend on it."

**"Would you use this at our company?"**
"Yes, if the strong model costs at least five times more, there are graded examples, and some mistakes of a cheap model are acceptable. Otherwise start with a cache and one well-chosen cheaper model."

---

## 7. How it works, and why like this

**What does the router read?**
"16 numbers. Ten about the question, such as its length, the share of digits, whether it contains code, how many options. Five about the cheap answer, such as its length, whether it sounds unsure, whether there is no answer at all. And one: does the second model pick the same option?"

**What does it predict?**
"Two things. How much better GPT-5 would be, from -1 to 1, and what GPT-5 would charge. Then it divides. It is like shopping with a fixed budget: first buy what gives the most for each rupee."
*Next: why not predict 'is the cheap answer wrong'?* "If both are wrong, GPT-5 brings nothing and costs a lot."

**Why must the bill be predicted?**
"GPT-5 thinks before it answers and charges for the hidden thinking. A short question can be expensive. A long answer from Qwen3 is a good hint that GPT-5 will also think long."

**Why LightGBM and not a neural network?**
"16 numbers and about 7,000 examples are small, and trees are strong there. On the older data four kinds of models stopped at the same place when they saw only the question. The limit was the information, not the model. So I looked for new information, the cheap answer."

**Why no embeddings?**
"They tied on validation, 40.2% without and 40.4% with them. When two are equal I take the simpler one. Without them the service has no PyTorch and fits in 512 MB."

**Why ask a second model only on multiple choice?**
"C and C are the same, that is exact. Two long texts can say the same with other words, and my word comparison can't see that. On validation, always asking was a little worse than never asking. Only on multiple choice it helped."

**How is a plan such as 'about 25%' set?**
"There are three limits: when to go straight to GPT-5, when to skip the check, and when to send on after the check. I try combinations on validation questions and keep the one with the best quality inside the budget. Then they are frozen. On new questions it cost 25.0%."

**What happens when something breaks?**
"The strong model is down: two more tries with growing waits, then the cheap answer, marked as a fallback. The cheap model is down or returns nothing: ask the strong one. The budget is used up: only the cheap model answers, so the bill almost stops, but not completely."

**What about waiting time?**
"A kept answer waits for the cheap model. A question that goes on waits for two calls. My own code adds a few milliseconds. With real models I haven't measured it at scale."
*Next: do you stream?* "Yes, as soon as it is certain which answer will be returned: at once if the question settles it, or after the check when GPT-5 takes over. A cheap answer that is checked comes in one piece. I don't want to show a text and then replace it. If the connection breaks in the middle, the user gets an error,
because a second model would not continue the first one's sentence."

**Is the API safe to expose?**
"Each user can have a key, a rate limit and a monthly budget of their own. Keys are compared in constant time, and only the name is stored. Texts are never stored. What I would still add: keys as hashes in a database, so that I can take one away without a restart. And the statistics page is public."

**Why SQLite?**
"One process and little traffic. With several servers I would use Postgres, and Redis for the cache and the rate limit."

### Trees, one level deeper

The maths with a worked example is in part 5 of the [study guide](STUDY_GUIDE.md).

**How does a tree make a prediction?** "It asks yes-or-no questions about the numbers, such as 'do the two answers agree?', until it reaches a leaf. The leaf holds a number."

**And gradient boosting?** "Start with the average. Each new tree learns what is still left over, and only 3% of its answer is added. Mine has 200 trees with at most 7 leaves."

**Which loss?** "Squared error for the gain, and squared error on the logarithm of the bill. The logarithm is there because a few bills are a hundred times larger, and they would decide everything."

**How does a tree choose a split?** "It adds up the leftovers on each side. The gain is sum squared divided by count plus lambda, for both sides, minus the same before the split. Large and equal leftovers on one side mean a good split."

**LightGBM or XGBoost?** "Both boost trees. LightGBM grows the leaf that gains most, XGBoost by default grows level by level. Both can sort values into bins, which makes them fast. With 7,000 rows both would do. I took LightGBM because it is fast on a normal processor and its models are small text files that I can keep in Git. Both handle missing values by themselves, and I need that when no second model was asked. I didn't compare the two, so I don't claim that one is better here."

**What is the danger of growing leaf by leaf?** "One deep branch around a few examples, so overfitting. I limit the leaves to 7 and want at least 60 questions in each. I didn't set a maximum depth, because 7 leaves can't be deeper than 6."

**Learning rate and number of trees?** "They belong together. Half the step needs about twice the trees. With 400 larger trees the training score went up and the score on new questions went down, so I use 200 small ones."

**Do you have categorical features? Is there class imbalance?** "No categories, all 16 are numbers. LightGBM could split on groups of categories. Imbalance, yes: GPT-5 is better on 15% of the questions, equal on 73%, worse on 11%. I don't rebalance, because I predict an average gain, and rebalancing would destroy the calibration."

### Hard cases

| Question | Answer |
| --- | --- |
| A model can be confident and wrong? | Yes, often. So I don't ask it how sure it is. I use signs from outside: length, unsure words, a second model. When both cheap models agree on a wrong option, my router can miss it |
| Plausible but false? | That is its weak spot. In the demo page four of eleven examples are mistakes, and two of them are exactly this |
| Maths? | Weak. Long maths answers from GPT-5 are expensive, so almost all stay with Qwen3: 78% right, GPT-5 85%. A larger plan or `strong` helps |
| Code? | The check can't run the code. The setting `ALWAYS_STRONG=code` sends it to GPT-5 |
| Unclear questions? | No special step. The app should ask back. A router can only choose who answers |
| Empty, unreadable or late answers? | An empty cheap answer goes to the strong model. If no option can be read from it, that is one of the 16 numbers and a warning sign. A call may take 30 seconds and is tried three times, then the strong model takes over |
| Sent up for nothing? | It costs money, not quality. It happens on 21% of all questions with the 25% plan |

### Running it

**What does "OpenAI-compatible" mean?** "The same address, the same JSON in and out, and the same streaming events. An app changes only the base address. I tested it with the official Python client. Not supported are tool calls and images. They are refused with a clear message instead of being ignored."

**How do you avoid duplicate requests when you retry?** "I only retry when no answer came: overload, a server error, a lost connection. A chat request changes nothing in the world, so a duplicate costs money but does no harm. The exception is a timeout: the first try may have been billed, and I don't see that. If a request could trigger an action, I would send an id with it, so the server does it once."

**How do you see which model answered?** "Every answer carries the model, the reason, the cost and an id. The same is stored as one row and one JSON line in the log, with the time and the length of the question but not its text. `/v1/stats` and `/metrics` show the totals."

**A provider changes its prices?** "I change one line in `config.yaml` and restart. The gateway computes the price gap and takes the limits that were fitted for it. Nobody warns me about a new price, so I would check the bill against my own count each day."

**A new model comes out?** "The router has to learn again, because it knows the gap between two certain models. I need answers of the new model to about 1,000 graded questions, train, run the same test, and let it decide in the shadow before it goes live. The trained files are in Git, so going back is one commit."

**How do you notice drift?** "By three signs. The incoming numbers change: length, share of code, share with options, compared week by week. The share sent to GPT-5 leaves its usual range. And on a small random share that goes to both models, the promised gain and the real gain drift apart. The last one is the real proof. It isn't built, because there is no real traffic yet."

**One million requests a day?** "That is 12 a second on average, perhaps 100 at the peak. One process handled 190 to 340 a second, depending on the machine, with pretend models that answer at once. So the computing is easy, the state is hard:

1. Three or more equal servers behind a load balancer. Cache, rate limits and budgets move to Redis, because today each process has its own.
2. Traces go through a queue to Postgres. Today SQLite writes them inside the request.
3. More than one provider, with a switch that stops asking one that keeps failing.
4. Quality: 1% at random goes to both models. That is 10,000 comparisons a day, and an alarm if the gain is not as promised.
5. A new router first gets 5% of the traffic, and goes back by itself if quality falls.

In money: GPT-5 for everything would be about $28,500 a day at my questions' length, the 25% plan about $7,200."

---

## 8. Basics they may ask in between

| Question | Answer |
| --- | --- |
| Cascade or routing? | Routing chooses before any call. A cascade calls the cheap model first and may go on. This project can do both |
| What is gradient boosting? | Many small trees in a row. Each corrects what the sum of the earlier ones still gets wrong |
| What is overfitting? | Good on seen questions, bad on new ones. In this project 68% against 24% |
| How do you fight it? | Fewer and smaller trees, more questions in each leaf, more data. Choose on questions that were not trained on |
| Why training, validation and test? | Learn, choose, report. Who chooses on the test reports a number that is too good |
| What is a bootstrap? | Draw as many questions as you have, with repeats. Compute the result. Do it 2,000 times. The middle 95% is the interval |
| Why compare two routers in pairs? | Both get the same questions, so hard questions hit both. The difference is measured much more exactly |
| Micro or macro average? | Micro: every question counts the same. Macro: every group counts the same. Here 100.9% and 95.5% |
| What is TF-IDF? | Counts words, and rare words count more |
| What is selection bias here? | Learning only from questions that were sent up. You never see what went wrong with the others |

## 9. Did you build this yourself?

This is the most dangerous question of all, and the only good answer is the true one. Nobody can check your memory, but everybody can ask "then change it now".

**Say it like this:** "An AI assistant wrote most of the code and ran the experiments. I chose the project and set the rules: public data, no paid calls, only real results, and an evaluation that holds up. Then I studied it until I could explain each part and each number. The README says that an assistant was used."

Say only the sentences that are true for you on that day. The answers in this guide say "I" because you will speak them. If somebody asks who typed the code or ran a test, the answer is the one above.

Then prove it. Before the interview, write these three again from an empty file, without help. Each is short, and they are the heart of the project:

1. `curve` in `policy.py`: sort, add up, get the cost curve. The four-question example in the study guide is your test.
2. One split of a tree by hand, with the numbers from part 5 of the study guide.
3. The request path on a whiteboard: key, budget, cache, decision 1, cheap model, decision 2, strong model, record. And for each arrow: what if it fails?

| They ask | An honest answer |
| --- | --- |
| Can someone else repeat your results? | Yes. The data is public, the seeds and the exact package versions are fixed. The preparation was run again from the start and gave identical reports |
| Your biggest mistake? | Part 4: I took over settings from the old data without testing them again |
| What would you decide differently? | Start with the simple table by kind of question, and with the strict test. I built both last, and they taught me most |
| Where is the original work? | Not in the parts. In the questions: what does a rule without learning score, does the second opinion earn its money, what does the average hide |
| Production-ready or experiment? | The gateway is tested, runs online and handles failures, but on one server with one SQLite file. The saving is proven on benchmarks, not on real users |
| What would you not like to defend in a code review? | Four things. The trees and SQLite run inside the async loop, a few milliseconds each time. Cache and limits live in one process. Two free texts are compared only by shared words. And a slow cheap model can cost 90 seconds before the strong one is asked, three tries of 30 |
| How would you test it without this data? | I did, on two others: 36,497 older prompts with other models, and 380 live questions. The method worked on the first and proved nothing on the second, because the prices were too close |

## 10. Honest "I don't know yet"

Say what you would do to find out.

- **Do token probabilities beat the second opinion?** The data has none. I would log them with an open model and add them as a feature.
- **How often must it be trained again?** I only know that a new pair of models needs it. I would watch the random share that goes to both.
- **Do users notice the waiting?** I would measure the time to the answer, and how many people leave, with and without the router.
- **Would a language model compare two long answers better?** Probably, but it is another paid call. I would test if it earns its price.
