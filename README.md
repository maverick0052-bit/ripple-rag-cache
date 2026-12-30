# Ripple

Ripple is a question-answering service for documents. It saves its answers, so a repeated question costs nothing. When a document changes, Ripple finds the saved answers that the change can affect. It checks only those answers.

## What it does

1. **Answer.** The service finds the 5 closest passages. A language model writes the answer from these passages.
2. **Route.** A short question with a close passage goes to the small model. All other questions go to the large model.
3. **Save.** The service saves the answer. The next person who asks the same question gets the saved answer.
4. **Ripple.** You add, edit or delete a document. Ripple finds each saved answer whose 5 closest passages changed.
   - If only the markup changed, Ripple keeps the answer. It makes no model call.
   - If the words changed, the service blocks the answer. The small model checks it.
   - A correct answer stays. A wrong answer that people ask often gets a new text. A wrong answer that is rare, or an unclear one, is deleted.
5. **Measure.** The dashboard shows the cost, the latency, the cache hits, the routes and the Ripple work.

![The Ripple dashboard after a small demo with 5 questions: cost, latency, cache hit rate, routes and document changes](docs/dashboard.png)

*A demo with 5 questions on the FastAPI documentation. The numbers in this picture are not test results. The high p95 comes from one slow request.*

## Results

These are small tests. All costs are estimates from Groq's list prices.

**The service, 40 requests** (24 new questions, 8 exact repeats, 8 rewordings; local Llama 3.1 8B and 3.2 3B models on one PC)

| | Large model, no cache | Router and cache | Difference |
| --- | --- | --- | --- |
| Estimated cost | $0.0108 | $0.0057 | 47% lower |
| Median latency | 1.60 s | 0.78 s | 51% lower |
| p95 latency | 2.78 s | 2.30 s | 17% lower |

The test does **not** show that the quality of the answers stayed the same.

**Document changes, 92 questions on five years of FastAPI documentation edits**

| Policy | Deletions in 5 years | Wrong answers left (estimate) |
| --- | --- | --- |
| Delete by changed page | 1,251 | 1 |
| Delete by changed passage | 499 | 8 |
| Delete the answers that Ripple finds, no check | 560 | 0 |
| Ripple with the check by a local 3B model | 316 | 49 |

The table counts events: one saved answer can be reached, deleted and saved again many times. More than half of the wrong answers were already wrong before the change, because the model that wrote them made a mistake. The 0 assumes that an answer stays good when its 5 closest passages stay the same.

- **What worked:** Ripple finds the affected answers with 55% fewer deletions than "delete by changed page". Most of this comes from looking at passages and not at pages. The search for new text adds 61 deletions, with an estimated 8 wrong answers in them.
- **What did not work:** the check by the small local model. It found 3 of 8 wrong answers and rejected 40 of 47 good ones. The service uses a larger hosted model for the check. That model has no finished test with the current prompt.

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

To make the main result tables again from the saved model replies, use `.venv\Scripts\python local/run.py report`. This needs the embedding model, but no key. `.venv\Scripts\python stage3/policies.py stage3/events` makes the policy table. The steps that replay the documentation history need a clone of the FastAPI repository, which is not included.

## Settings

Put these in `.env` or in the environment. All are optional.

| Name | Default | Use |
| --- | --- | --- |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | Any service with the OpenAI chat format |
| `LARGE_MODEL` | `openai/gpt-oss-120b` | The model for hard questions |
| `SMALL_MODEL` | `openai/gpt-oss-20b` | The model for easy questions and checks |
| `RIPPLE_DB` | `ripple.db` | The database file |

If you change the models, add their prices to `ripple/prices.json`. A model without a price has a cost of 0.

## Limits

- Costs are **estimates** from list prices. The free tier of Groq sends no bill.
- The free tier permits 100 requests a day for each model. When the limit is reached, `/ask` gives error 503 and says when to try again. Saved answers continue to work.
- If the limit stops a check, the unchecked answers stay blocked. Send any document again to continue.
- SQLite and NumPy hold the vectors. This is sufficient for approximately 50,000 passages. A larger project needs a vector index, for example PostgreSQL with pgvector.
- The service has no login. Keep it on your own computer.
- The cache accepts only questions that are almost the same. Refer to the report for the reason.
- The check after a document change can be wrong. Refer to the results.

## Files

| Path | Contents |
| --- | --- |
| `ripple/` | The service, the dashboard and the prompts |
| `stage1/` | The test on the FastAPI documentation history: does a change make saved answers wrong? |
| `stage2/` | The cache threshold test, and the comparison with "large model, no cache" |
| `stage3/` | The comparison of refresh policies |
| `local/` | The tests on local models, the labels and their results |
| `tests/` | The tests |
