# Ripple: report

2026-12-30. Every number comes from a result file in this repository.

## Summary

- **Cache and router: cheaper and faster in a small test.** On 40 requests (8 of them exact repeats), the estimated cost was 47% lower than "large model for everything", and p95 latency fell from 2.8 s to 2.3 s. In a blind comparison of the 22 different answers, Ripple's answer was better in 7, the large model's in 10, and 5 were equal. This is no clear difference, but it does not show that quality stayed the same.
- **Finding the affected answers: useful.** In a replay of 92 questions on five years of real documentation edits, it makes 560 deletions where "delete by changed page" makes 1,251. A simpler rule, "delete by changed passage", makes 499 but misses new text (an estimated 8 wrong answers stay).
- **Checking the affected answers with a small model: failed.** The local 3B model found 3 of 8 wrong answers and rejected 40 of 47 good ones. The hosted model (Groq `gpt-oss-20b`) was much better: it found 6 of 8 and kept 38 of 46. But the rule, fixed before the test, needs 7 of 8. So the service now deletes every affected answer, and the check is an experimental setting.
- **Reworded questions: not solved.** The cache catches repeats only. A yes/no question to the hosted model gave 2 wrong hits in the first 3 pairs, so the service does not use it.

## In simple words

Many companies let an AI answer questions from their documents. Each answer costs money and takes time. So the service saves its answers. When a person asks the same question again, the saved answer is free and fast.

But documents change. Then some saved answers become wrong. There are two easy solutions, and both are bad:

- Keep all answers. Some of them are wrong.
- Delete every answer that used a changed page. Most of them were still correct, and you pay for them again.

Ripple does something between the two. When a document changes, it finds the saved answers that the change can affect. It deletes only these answers. I also tried a small, cheap AI model that checks these answers first, to keep the correct ones.

The tests show that the first half (find) works well. The second half (check) missed too many wrong answers, so it is off by default.

## What was built

- A service that answers questions from documents, with a cache, a router (easy questions to a small model, hard questions to a large model) and a log of cost and latency for each request
- Ripple: find and delete the saved answers that a document change affects. An experimental setting checks and repairs them
- A dashboard
- Tests, and the experiments in this report

The service uses Groq: `gpt-oss-120b` (large) and `gpt-oss-20b` (small). Sentence model: `all-MiniLM-L6-v2`, on the PC.

**The tests use two groups of models.** Groq's free tier permits about 100 requests a day for each model, so the first test and the three last tests ran there. The other answers and checks ran on the PC.

| | Large | Small | Judge (tests only) |
| --- | --- | --- | --- |
| Groq | `gpt-oss-120b` | `gpt-oss-20b` | `qwen3.8-27b` |
| This PC (RTX 5060, 8 GB) | Llama 3.1 8B | Llama 3.2 3B | Qwen3.5 9B |

The local results do not describe the quality or the speed of the Groq models.

## Prior work, and what is different here

**What happens to saved answers when documents change**

| Work | What it does | Difference from Ripple |
| --- | --- | --- |
| [CacheSense](https://ieeexplore.ieee.org/document/11621808/) (June 2026), the closest work | Compares a changed document with the saved questions, deletes the similar ones, and labels entries fresh, at-risk or expired. Tested on a simulated FAQ of 500 documents | Ripple uses the same reverse search and also deletes the answers that it finds. It ignores changes of markup only. The check before the deletion is experimental. The test uses real edits |
| [GroundedCache](https://arxiv.org/abs/2605.27494) (May 2026) | Each time it reuses an answer, it searches again and tests if the new passages support the answer. Its median latency is 1.04 to 1.07 times that of no cache | Ripple does its work once, when the document changes. A cache hit needs no new search and no check |
| [FinCacheServe](https://arxiv.org/abs/2607.26076) (July 2026) | Reuses an answer only while its document versions and evidence fingerprints are unchanged | Ripple also looks for new text that the answer never used |
| [FreshCache](https://arxiv.org/abs/2607.04281) (July 2026) | Estimates from age how probable it is that a saved result is out of date. It also reports that only 34.3% of 396 confirmed changes affected the answer | Ripple reacts to the change itself, not to age |
| [LLM Memory After Source Revocation](https://arxiv.org/abs/2612.12564) (December 2026) | Compares deleting, screening and rewriting stored notes when a source is withdrawn | Ripple handles edits and new documents, not only withdrawn ones |
| [Safe and Sufficient Caching](https://aclanthology.org/2026.emnlp-industry.75/) (October 2026) | Saves the passages, not the answers, and checks access rights and document versions before reuse | Ripple saves the answers |
| [StaleBench](https://zenodo.org/records/20697152) | Measures how long a RAG system keeps giving the old answer after a fact changes | A benchmark, not a cache. Not used here |

**The cache, the router and the dashboard**

| Work | What it does |
| --- | --- |
| [Weir](https://github.com/yatinannam/weir) | A public project with a semantic cache, a model router and cost for each request. On its own test set it reports 45% lower cost when each question is asked once, and 94% lower on repeat-heavy traffic. A rule that compares names and terms blocks wrong matches. It refreshes with a 24-hour limit, a version of the whole document set, and manual deletion by source document |
| [vCache](https://arxiv.org/abs/2502.03771) | Learns a similarity threshold for each saved question, with a limit on the error rate |
| [Optimal caching and model multiplexing](https://arxiv.org/abs/2306.02003) | Theory and simulations for a cache and a model router together |

For the papers and StaleBench, these descriptions come from the abstracts, not from the full texts. For Weir, they come from its README.

**The basic service (cache, router, dashboard) is not new. Weir does it, with more features and more tests.** The parts of Ripple are not new one by one: the reverse search, the check and the rewriting all exist.

**The gap.** In the work that I found, no system does these things together when a document changes: find the saved answers that new or edited text reaches, check if each answer is now wrong, and repair it through the model router. I built this, but the check did not meet its rule. So it is an experimental setting, and the default (find and delete) is close to CacheSense. I also found no test on a real edit history that includes added pages. So the main addition of this project is the measurement: what real documentation edits do to saved answers, how many deletions each policy needs, and how well a small model can check the answers. It is a small addition, and the search was not exhaustive.

## Method

**Real history.** The English FastAPI documentation, replayed month by month from January 2021 to January 2026. For each question, the 5 closest passages before and after each month are compared.

**Two question sets.**

1. 1,196 titles of real FastAPI GitHub issues.
2. 92 questions written by Claude from random documentation passages, before looking at which passages changed later. Set 1 turned out to be a poor test, because the documentation answers few of those titles.

**Kinds of change.** (a1) New text reached the question, and no page that the answer used changed. (a2) New text reached it, and such a page changed. (b) A page changed, but the same 5 passages came back. (c) A passage that the answer used changed.

**Labels.** The large model wrote the old answer from the old passages. Then the answer was compared with the new passages.

- *85 cases from the GitHub titles:* the Groq judge gave the verdict. Claude labelled 28 of them without seeing it, and agreed in 28 of 28.
- *55 cases from the written questions:* **Claude's labels are the reference** (`local/labels.json`, one reason for each case). The plan was to use the local judge. It failed: it gave the same verdict as Claude in only 6 of the 28 cases above, and it called 4 of those 28 good answers wrong. So Claude read all 55 cases in random order, from the question, the old answer and the passages. The labels were saved before the Groq judge ran. They are not fully blind: Claude had already seen the local judge's and the small model's verdicts on 12 of the 55, while examining the failure.
- *Control:* the Groq judge then reached 30 of the 55 cases before its daily limit. It agreed with Claude in 29 of 30. The 30 are not a random sample. They contain all 15 cases of kind a1, 15 of the 20 cases of kind a2, and none of the 20 cases of kind c, so the labels for kind c have no second opinion.

**No human checked the labels.**

**Samples.** The cases are random inside each kind of change, with a fixed number for each kind and each question used once. The 85 cases have 25 of a1, 25 of a2, 10 of b and 25 of c. The 55 cases have 15 of a1 (all that exist), 20 of a2 and 20 of c, only with changed words. Kind c is by far the most frequent in reality. So a share of the sample is not the share in reality. Section 6 weights the kinds by their real frequency.

## Results

### 1. What does a change reach? (no AI model, exact counts)

GitHub titles, 60 months (`stage1/reach_*.json`):

| | Count |
| --- | --- |
| Deletions if you delete by changed page | 24,276 |
| ...where the 5 passages stayed the same, word for word | 14,640 (60%) |
| New text entered the top 5 | 9,284 |
| ...missed if you delete by changed page | 630 (7%) |

Delete-by-page mostly deletes answers that did not need it. It also misses some new text.

### 2. Do the reached answers become wrong?

**GitHub titles, 85 cases, Groq models** (`stage1/verdicts.json`):

| Verdict | Cases |
| --- | --- |
| Now wrong | 4 |
| Still correct | 23 |
| Not answerable before or after | 57 |
| Not sure | 1 |

- Of all cases in the sample: 4 of 85, 5% (95% interval 2% to 12%).
- Of the cases with a "correct" or "wrong" verdict: 4 of 27, 15% (95% interval 6% to 33%).
- Two of the four are clearly wrong. Two are arguable.
- Claude's 28 blind labels agreed with the judge in 28 cases. None of those 28 was "wrong", so this does not show that the judge finds every wrong answer.

**Written questions, 55 cases** (`local/results.json`). Old answers from the local 8B model, labels from Claude:

| Verdict | Cases |
| --- | --- |
| Now wrong | 8 |
| Still correct | 41 |
| Not answerable before or after | 6 |

- Now wrong in the sample: 8 of 55, 15% (95% interval 8% to 26%). With the Groq judge's verdicts for its 30 cases, it is 9 of 55. The one disagreement is case 12, an answer with invented code that was also bad before the change.
- **4 of the 8 were already wrong or badly flawed before the change.** The local 8B model made a mistake, and the change did not cause it. So the change itself made 4 of 55 wrong, 7% (95% interval 3% to 17%).
- Weighted by the real frequency of each kind (416 events with changed words): about 19% wrong, and about 6% made wrong by the change. These weighted numbers rest mostly on the 20 cases of kind c.
- By kind: a1 (new text only) 1 of 15, a2 (new text and a changed page) 3 of 20, c (a used passage changed) 4 of 20.
- 5 of the 8 say that the documentation has no answer. The new passages have one. For 2 of the 5, the old passages had it too.

In both question sets, most answers that a change reaches are still good.

### 3. Can the small model find the wrong answers?

- **Groq, first version, 85 cases:** it found 1 of 4 wrong answers and raised 8 false alarms on 81 good ones. This did not work.
- **Local 3B model, improved version, 55 cases that it had never seen:** it did not work. The prompt was fixed before the run, and this is the first and only run.

| Reference | Wrong answers found | Good answers rejected |
| --- | --- | --- |
| Claude's labels | 3 of 8 (95% interval 14% to 69%) | 40 of 47 (95% interval 72% to 93%) |
| With the Groq judge's verdict for its 30 cases | 4 of 9 | 39 of 46 |

The replies of the local model show why. For all 45 real answers, the model reported a conflict, also where the passages agreed with the answer. It wrote the word "conflict", which is not one of the permitted verdicts. In 43 cases no permitted verdict followed. The code reads that as "not sure", and the service deletes such answers. For all 10 answers that contained a refusal ("not in the docs"), it said that the documentation still has no answer, also in the 4 cases where it has one now. So its verdict shows only whether the saved text is a refusal, not whether it is wrong.

One local check took 0.75 s (median) and has an estimated cost of 58% of one answer from the large model.

**Groq `gpt-oss-20b`, improved version, the same cases** (`stage4/`). This is the check that the service has. The rule was fixed before the first request, in a local commit (2026-12-30, 15:24): the check stays on only if it finds at least 7 of the 8 wrong answers and keeps at least 24 of the 47 good ones.

- Result: it found **6 of 8** wrong answers and kept **38 of 46** good ones. The rule is not met, so the check is now off by default. With the Groq judge's verdict for case 12, it found 6 of 9 and kept 37 of 45. The rule is not met then either.
- The test stopped at case 54 of 55, when the second wrong answer was missed. The last case is a good answer. It cannot change the decision.
- This is close. One more correct verdict changes the decision, and 8 wrong answers are too few for an exact rate. The rule stays as it was.
- Both missed answers were real answers (cases 35 and 41). It found all 4 refusals that the documentation can answer now, and 2 of the 4 wrong real answers.
- Claude's labels are the reference. In 3 of the 8 rejected good answers (cases 8, 24 and 47), Claude's own notes also name an error in the old answer, but not a conflict with the new passages. So a part of the rejections is useful. The labels were not changed after the run.
- The local 8B model wrote the old answers. The service uses larger models, and their errors can be different.
- One check took 0.79 s (median) and has an estimated cost of $0.00026. For comparison, the 26 real answers (not refusals) from the large Groq model in the first test cost $0.00041 each (estimate, mean). The questions are different, so this is only a rough comparison.

**Repair.** 7 of the 8 wrong answers were written again from the new passages by the model that the router chose (local 3B or 8B). Claude read them: 1 of 7 was fully correct (`local/repair_labels.json`). The eighth was not repaired, because the local judge, which chose the cases, had missed it.

### 4. How strict must the cache be?

Claude labelled 116 pairs of similar question titles (`stage2/threshold.json`):

| Similarity at least | Hits that are clearly right |
| --- | --- |
| 0.70 | 15% |
| 0.80 | 44% |
| 0.90 | 60% (only 5 pairs) |

A clearly wrong pair scores 0.92 ("extra parameters" and "multiple valid parameters"). So the threshold is 0.95. At 0.95 the cache missed all 20 reworded questions (`stage2/reworded.json`): **it catches repeats and nearly identical wording, not free rewording.**

Other sentence models (`stage2/models.json`). Each row uses the lowest threshold that lets no labelled wrong pair through, chosen on the same pairs, so the results are optimistic:

| Model | Reworded questions caught |
| --- | --- |
| `all-MiniLM-L6-v2` (in use) | 2 of 20 |
| `bge-small-en-v1.5` | 1 of 20 |
| `paraphrase-MiniLM-L6-v2` | 2 of 20 |
| `all-mpnet-base-v2` | 1 of 20 |
| `quora-distilroberta-base` (reads both questions together) | 4 of 20 |

**A yes/no question to the small model.** For a match below 0.95, the local 3B model was asked if the saved answer also fits the new question. The table shows cache hits on 119 labelled pairs:

| | Same answer fits (24) | Reworded by Claude (20) | Other question (75) |
| --- | --- | --- | --- |
| Similarity 0.95 only | 1 | 0 | 0 |
| With yes/no check from 0.70 (fixed before the run) | 19 | 8 | **29 wrong hits** |
| With yes/no check from 0.80 | 14 | 5 | 9 wrong hits |

It catches more, but it gives the answer to a different question too often.

**The same question to Groq `gpt-oss-20b`** (`stage4/`), one pair in each request, as a service would do it. The rule was fixed before the first request: at most 1 wrong hit, and at least 8 of the 20 rewordings caught. Only pairs with a similarity from 0.70 to 0.95 need the question: 10 rewordings and 39 other questions.

- Result: the model said yes to all of the first 3 pairs. One was a rewording. **2 were other questions, so the rule was not met** and the test stopped.
- 3 pairs are too few for a rate. They are sufficient for the rule only.
- The 2 wrong hits: "openapi generation crashes for Models with nested `None`" with "openapi.json throws error when generated with nested models", and "Swagger UI Config" with "Adding custom authentification to swagger UI". Claude labelled these pairs from the titles only.
- Decision: the threshold stays at 0.95, and the cache catches repeats only.

### 5. The service against "large model, no cache" (40 requests, local models)

The stream has 24 different questions, then 8 exact repeats and 8 rewordings. Claude chose these shares. They are not from real traffic, and the saving from the cache depends directly on them. Latency is on this PC, with the model loaded and one request at a time. Cost is an estimate: local token counts at Groq's list prices.

The 40 results are calculated from single measured calls: each model answered each of the 32 different texts once, and each policy is replayed on the stream.

| | Est. cost | p50 | p95 | Answers from large / small / cache | Quality score (weak) |
| --- | --- | --- | --- | --- | --- |
| Large model, no cache | $0.01077 | 1.60 s | 2.78 s | 40 / 0 / 0 | 0.86 |
| Small model, no cache | $0.00565 | 0.79 s | 2.11 s | 0 / 40 / 0 | 0.78 |
| Router, no cache | $0.00709 | 1.03 s | 2.30 s | 11 / 29 / 0 | 0.80 |
| **Router and cache (Ripple)** | **$0.00574** | **0.78 s** | **2.30 s** | 8 / 24 / 8 | 0.80 |
| Router, cache and yes/no check | $0.00554 | 0.79 s | 2.30 s | 8 / 21 / 11 | 0.76 |

- Ripple against "large model, no cache": estimated cost 47% lower, p50 51% lower, p95 17% lower.
- The router alone gives 34 of the 47 points of the cost saving.
- The cache answered the 8 exact repeats and none of the 8 rewordings.
- "Small model for everything" costs slightly less than Ripple. The reason to use the router is quality, and this test cannot prove that.
- **It is not shown that quality stayed the same.** The score is 0.06 lower (95% interval 0.24 lower to 0.11 higher). The grades come from the local judge, which failed the verdict test above. Use the column only as a weak sign.

**A better quality test, with the Groq judge** (`stage4/`). For 10 of the 32 different questions, Ripple and "large model, no cache" give the same answer. For the other 22, `qwen3.8-27b` saw both answers and the passages, without names. Each system was first in 11 of them.

| Ripple's answer better | Large model's answer better | Equal |
| --- | --- | --- |
| 7 | 10 | 5 |

- No clear difference (two-sided sign test without the ties, p = 0.63).
- This does not prove equal quality. With 17 decided questions, the test can find only a large difference, and the count is in favour of the large model.
- The judge chose the first answer in 10 of the 17 decided questions, so it shows no strong preference for a position.
- The answers are from the local Llama models, not from the Groq models of the service. One AI judge decided, and no human checked it.

### 6. Refresh policies on the replay

The 92 written questions, each saved at its start month and followed to January 2026 (`stage3/policies.json`). **The table counts events, not questions:** each month in which a change reaches one answer counts once, so one answer can count many times. The numbers of deletions are exact, except for Ripple with the check. The other columns are estimates, scaled up from the 55 labelled cases.

"Wrong left" has two numbers. The first counts every reached answer that is wrong after the change. The second counts only the answers that were good before the change and wrong after it.

| Policy | Deletions in 5 years | Wrong left (all) | Wrong left (made wrong by the change) | Good answers deleted | Est. cost |
| --- | --- | --- | --- | --- | --- |
| No refresh | 0 | 79 | 23 | 0 | $0 |
| Delete all, every month | 3,604 | 0 | 0 | 3,525 | $0.97 |
| Delete all, every 3 months | 1,201 | 53 | 16 | 1,175 | $0.32 |
| Delete by changed page | 1,251 | 1 | 1 | 1,173 | $0.34 |
| Delete by changed passage (only passages that the answer used) | 499 | 8 | 6 | 428 | $0.13 |
| **Delete all affected answers, no check** | **560** | **0** | **0** | **481** | **$0.15** |
| Ripple with the check (local 3B model) | 316 | 49 | 17 | 287 | $0.15 |

- **To find the affected answers is the useful part.** It deletes 55% fewer answers than "delete by changed page", at an estimated 55% lower cost.
- Most of that saving comes from looking at passages and not at pages. The simple rule "delete by changed passage" deletes even fewer (499). The similarity search adds 61 deletions for new text, and these hold an estimated 8 wrong answers that the simple rule keeps. That estimate rests on only 4 wrong cases of 35.
- **The local check does not pay for itself.** It costs the same as deleting all affected answers, and it leaves wrong answers in the cache. The Groq check is not in this table, because its test stopped early.
- Most of the 79 wrong events were not caused by a change: the local 8B model had made a mistake before. In a service, a better model for the answers would remove more errors than a better refresh rule.
- The 0 for "delete all affected answers" is partly an assumption: if the same 5 passages come back unchanged, the answer is counted as still good. No test covers that.
- With the Groq judge's verdicts for its 30 cases, Ripple leaves 44 wrong answers instead of 49. The conclusion is the same.

## What did not work

- The first check prompt missed 3 of 4 wrong answers on Groq. The improved prompt failed on the local 3B model, and missed 2 of 8 on Groq (section 3).
- The local 9B judge agreed with only 6 of 28 labels. In 18 of the 22 differences it wrote "not sure" where "not answerable" is correct, or called a refusal "still correct". In the other 4, it called a good answer wrong.
- The yes/no check for the cache gave 29 wrong hits on 75 pairs with the local model, and 2 wrong hits in the first 3 pairs on Groq.
- 6 of 7 repairs by the small local models were not fully correct.
- GitHub issue titles are a poor question set for this test: 59 of 85 old answers were "not in the docs".
- A sentence model alone cannot decide if two questions need the same answer.
- The first version of the code treated text such as `retries < 5` as markup, so a changed number could be missed. The code review found it. It is fixed and has a test.

## Limits

- All labels are from AI models or from Claude. No human checked them. For the 20 cases of kind c, only Claude's label exists.
- Claude also wrote the code and the questions, so the labels are not independent.
- Claude wrote the 92 questions, the 20 rewordings and the pair labels. Real users ask in other ways.
- The samples are small. Read the intervals, not only the shares.
- Most tests used small local models, not the Groq models of the service. Only the first test and the last three tests used Groq.
- The 28 labels for the judge test contain no "wrong" case, so they cannot show how well a judge finds wrong answers.
- The 40 requests are replayed from single calls. They are not live traffic, and nothing ran in parallel.
- p95 on 40 requests depends on the two slowest requests.
- One documentation set, one language.
- FastAPI pages load their code examples from other files. The replay sees the name of the example, not its code.
- Costs are estimates from Groq's list prices on 2026-12-29 (`ripple/prices.json`). The free tier sends no bill.
- The judge is a preview model on Groq and can disappear.

## What was cut to finish sooner

- The 85 Groq cases were not repeated on local models.
- The Groq judge did not finish the 55 cases: its daily limit was reached.
- The last three tests stopped as soon as their rule could not be met, to save requests.
- No larger samples, and no second code review.

## Resume line

> Built Ripple, a RAG service with answer caching, model routing and a cost and latency dashboard; in a 40-request test on local models with 20% repeated questions, it cut estimated LLM cost by 47% and p95 latency by 17% against always using the large model.

A second line, about the new part:

> Replayed five years of FastAPI documentation edits on 92 questions and showed that clearing only the cached answers whose closest passages changed needs 55% fewer deletions than clearing by source page.

Do not write "while maintaining answer quality" or "semantic caching". The tests do not show the first, and the cache catches only repeats.
