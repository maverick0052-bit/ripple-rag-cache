# Ripple

Ripple is a question-answering service for documents. It saves its answers, so a repeated question costs nothing. When a document changes, Ripple finds the saved answers that the change can affect. It deletes only those answers.

## What it does

1. **Answer.** The service finds the 5 closest passages. A language model writes the answer from these passages.
2. **Route.** A short question with a close passage goes to the small model. All other questions go to the large model.
3. **Save.** The service saves the answer. The next person who asks the same question gets the saved answer.
4. **Ripple.** You add, edit or delete a document. Ripple finds each saved answer whose 5 closest passages changed.
   - If only the markup changed, Ripple keeps the answer. It makes no model call.
   - If the words changed, Ripple deletes the answer. The next person who asks gets a new answer from the current documents.
   - An experimental setting lets the small model check the answer first. It is off, because the check missed wrong answers in the test.
5. **Measure.** The dashboard shows the cost, the latency, the cache hits, the routes and the Ripple work.

![The Ripple dashboard after a small demo with 5 questions: cost, latency, cache hit rate, routes and document changes](docs/dashboard.png)

*A demo with 5 questions on the FastAPI documentation. The numbers in this picture are not test results. The high p95 comes from one slow request. The experimental check was on.*

## Results

These are small tests. All costs are estimates from Groq's list prices.

**The service, 40 requests** (24 new questions, 8 exact repeats, 8 rewordings; local Llama 3.1 8B and 3.2 3B models on one PC)

| | Large model, no cache | Router and cache | Difference |
| --- | --- | --- | --- |
| Estimated cost | $0.0108 | $0.0057 | 47% lower |
| Median latency | 1.60 s | 0.78 s | 51% lower |
| p95 latency | 2.78 s | 2.30 s | 17% lower |

**Answer quality:** Ripple and the large model gave different answers to 22 of the 32 different questions. A Groq model (`qwen3.8-27b`) compared them without names. Ripple's answer was better in 7, the large model's answer in 10, and 5 were equal. This is no clear difference (sign test, p = 0.63), but the sample is small. It does **not** show that the quality stayed the same.

**Document changes, 92 questions on five years of FastAPI documentation edits**

| Policy | Deletions in 5 years | Wrong answers left (estimate) |
| --- | --- | --- |
| Delete by changed page | 1,251 | 1 |
| Delete by changed passage | 499 | 8 |
| **Delete the answers that Ripple finds (the default)** | **560** | **0** |
| Ripple with the check by a local 3B model | 316 | 49 |

The table counts events: one saved answer can be reached, deleted and saved again many times. More than half of the wrong answers were already wrong before the change, because the model that wrote them made a mistake. The 0 assumes that an answer stays good when its 5 closest passages stay the same.

- **What worked:** Ripple finds the affected answers with 55% fewer deletions than "delete by changed page". Most of this comes from looking at passages and not at pages. The search for new text adds 61 deletions, with an estimated 8 wrong answers in them.
- **What did not work:** the check of saved answers by a small model. Refer to the next table.

**Two ideas with a pass rule that was fixed before the test** (Groq `gpt-oss-20b`, `stage4/run.py`)

| Idea | Rule | Result | Decision |
| --- | --- | --- | --- |
| Check an affected answer before Ripple deletes it (54 of 55 cases) | Find at least 7 of 8 wrong answers, and keep at least 24 of 47 good ones | Found 6 of 8. Kept 38 of 46 | Off by default |
| Ask the model if a reworded question can use a saved answer (3 of 49 pairs) | At most 1 wrong hit, and catch at least 8 of 20 rewordings | 2 wrong hits in the first 3 pairs | Not used |

Each test stopped when its rule could not be met any more. Eight wrong answers are a small number: one more correct verdict changes the first decision. The first test used old answers from a local 8B model.

Claude (an AI model) wrote the questions and the labels. No human checked them. [REPORT.md](REPORT.md) has the method, all results, the related work and the limits.

## Before you start

You need:

- Windows with Python 3.13 and Git
- A free Groq API key from https://console.groq.com/keys

## Install

Do these steps in PowerShell, in the project folder.

1. Make the Python environment.

   ```powershell
   python -m venv .venv
   ```

2. Install the packages.

   ```powershell
   .venv\Scripts\python -m pip install -r requirements.txt
   ```

3. Make the model folder.

   ```powershell
   mkdir model
   ```

4. Download the embedding model (80 MB).

   ```powershell
   curl.exe -o model\onnx.tar.gz https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz
   ```

5. Unpack the embedding model.

   ```powershell
   tar -xzf model\onnx.tar.gz -C model
   ```

6. Make the settings file.

   ```powershell
   copy .env.example .env
   ```

7. Open `.env`. Put your key after `GROQ_API_KEY=`.

Git ignores the `.env` file. Do not send your key to other people.

## Run

1. Start the service.

   ```powershell
   .venv\Scripts\python -m uvicorn ripple.app:app
   ```

2. Open a second PowerShell window in the project folder.
3. Send a folder of Markdown files to the service.

   ```powershell
   .venv\Scripts\python -m ripple.ingest C:\path\to\your\docs
   ```

4. Open http://127.0.0.1:8000/docs in a browser. Use `POST /ask` to ask a question.
5. Open http://127.0.0.1:8000 to see the dashboard.
6. Change a document. Do step 3 again. The dashboard shows what Ripple did.

To delete a page, use `PUT /documents` with this body: `{"documents": {"page.md": null}}`.

## Test

```powershell
.venv\Scripts\python -m pytest -q
```

The tests do not call Groq. They do not need the embedding model.

To make the main result tables again from the saved model replies, use `.venv\Scripts\python local/run.py report`. This needs the embedding model, but no key. `.venv\Scripts\python stage3/policies.py stage3/events` makes the policy table. `.venv\Scripts\python stage4/run.py report` makes the results of the last three tests. The steps that replay the documentation history need a clone of the FastAPI repository, which is not included.

## Settings

Put these in `.env` or in the environment. All are optional.

| Name | Default | Use |
| --- | --- | --- |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | Any service with the OpenAI chat format |
| `LARGE_MODEL` | `openai/gpt-oss-120b` | The model for hard questions |
| `SMALL_MODEL` | `openai/gpt-oss-20b` | The model for easy questions and checks |
| `RIPPLE_CHECK` | off | Experimental. `1` lets the small model check and repair the affected answers. If not, Ripple deletes them |
| `RIPPLE_DB` | `ripple.db` | The database file |

If you change the models, add their prices to `ripple/prices.json`. A model without a price has a cost of 0.

## Limits

- Costs are **estimates** from list prices. The free tier of Groq sends no bill.
- The free tier permits 100 requests a day for each model. When the limit is reached, `/ask` gives error 503 and says when to try again. Saved answers continue to work.
- With `RIPPLE_CHECK=1`: if the limit stops a check, the unchecked answers stay blocked. Send any document again to continue.
- SQLite and NumPy hold the vectors. This is sufficient for approximately 50,000 passages. A larger project needs a vector index, for example PostgreSQL with pgvector.
- The service has no login. Keep it on your own computer.
- The cache accepts only questions that are almost the same. Refer to the report for the reason.
- With `RIPPLE_CHECK=1`: the check can keep a wrong answer. Refer to the results.

## Files

| Path | Contents |
| --- | --- |
| `ripple/` | The service, the dashboard and the prompts |
| `stage1/` | The test on the FastAPI documentation history: does a change make saved answers wrong? |
| `stage2/` | The cache threshold test, and the comparison with "large model, no cache" |
| `stage3/` | The comparison of refresh policies |
| `stage4/` | The last three tests on Groq, with the rules that were fixed before them |
| `local/` | The tests on local models, the labels and their results |
| `tests/` | The tests |

Licence: [MIT](LICENSE). [THIRD_PARTY.md](THIRD_PARTY.md) covers the FastAPI material.
