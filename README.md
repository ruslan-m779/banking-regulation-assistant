# Banking regulation assistant

Ask a question about banking regulation and get a short answer with page references. Every quote the language model gives is searched for in the source text by ordinary code, so an invented quote is flagged instead of trusted.

Built with Python, LangChain, Ollama and Streamlit. Everything runs on your own computer, free of charge and without an account.

## Documents

The program downloads four public documents on first use. They are not stored in this repository.

- Basel Committee, *Minimum capital requirements for market risk* (2019)
- Basel Committee, *Liquidity Coverage Ratio* (2013)
- FINMA Circular 2023/1, *Operational risks and resilience, banks*
- FINMA Guidance 08/2024, *Governance and risk management when using artificial intelligence*

## How it works

1. **Split.** Each PDF page is cut into chunks of about 1,200 characters. A chunk never crosses a page, so every chunk has one page number.
2. **Search.** Two rankings are combined: BM25, which matches words, and a small embedding model (`bge-small-en-v1.5`), which matches meaning. The model runs locally. Reciprocal rank fusion merges the two lists.
3. **Answer.** The six best chunks go to a language model through a LangChain chain. It must return a fixed structure: whether the question can be answered, the answer, and word-for-word quotes.
4. **Check.** Each quote is looked up in the chunk it cites. An answer counts as trusted only if it has quotes and all of them are found.

## Results

The test set has 39 questions: 33 with a known answer page and 6 that the documents cannot answer. The table shows how often a page with the answer was among the first 1, 3 or 6 chunks, for the 33 questions.

| Search method | Top 1 | Top 3 | Top 6 | Mean reciprocal rank |
|---|---|---|---|---|
| BM25 (words) | 0.58 | 0.73 | 0.91 | 0.69 |
| Embeddings (meaning) | 0.70 | 0.79 | 0.85 | 0.75 |
| Both combined | 0.73 | 0.91 | 0.94 | 0.81 |

In the top 6, that is 30, 28 and 31 of 33 questions. The gaps are small for a test set of this size, so they suggest that combining helps but do not prove it.

Combined search misses two questions. "Which two statistical tests are used for profit and loss attribution?" fails with every method, because the text says "test metrics" and the abbreviation "PLA". "What is the capital multiplier for the internal models approach?" fails because the text says "multiplication factor", and many pages repeat "internal models approach".

After the first run, one question turned out to have a correct page missing from its label (page 13 of the LCR standard). The label was corrected and all methods were scored again.

### Written answers

The model is Qwen3 4B, a small open model. It ran on all 39 questions once, and Claude compared its answers with the expected ones.

- 31 of the 33 answerable questions were answered correctly. One was declined because the search missed the right page, and one was wrong.
- 5 of the 6 unanswerable questions were declined. For the sixth, the model said that the value was not stated but still marked the question as answered.
- The quote check passed 27 answers, of which 26 were correct. It flagged 6: five correct answers with missing or inexact quotes, and the unanswerable question above.

**The quote check missed the wrong answer.** Asked for the two statistical tests used in profit and loss attribution, the model named profit and loss attribution itself and backtesting. Its quotes were real, but they did not support that answer.

The full list is in `evaluation/results/answers.csv`. Results change with the model settings: in an earlier run with other settings, 30 answers were correct and the quote check flagged both wrong ones.

## Run it

Tested with Python 3.13. The language model needs [Ollama](https://ollama.com/download), about 2.5 GB of disk space and ideally 8 GB of memory or more.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m pytest                        # fast tests, no model needed
python -m regassist.evaluate            # compare the search methods, no language model needed

# once, with the Ollama app open
ollama pull hf.co/Qwen/Qwen3-4B-GGUF:Q4_K_M
ollama create regulation-assistant -f Modelfile

streamlit run app.py                    # the dashboard
python -m regassist.evaluate --answers  # run the model on all 39 questions
```

Without Ollama, turn off "Write an answer with the language model" in the dashboard to use search alone.

Set `REGASSIST_MODEL` to try another model, for example a larger one from Ollama (`ollama:<name>`) or a paid one (`anthropic:claude-opus-5-6`, with `ANTHROPIC_API_KEY` set).

## Limits

- The quote check shows that a quote exists. It does not show that the answer follows from it, so a person still has to read the source.
- Tables and formulas are extracted from PDFs as plain text, and some formulas come out garbled.
- The questions were written by the project's authors while reading the documents, so they are probably easier than real ones.
- The Basel texts are international standards. The rules in force in Switzerland are in Swiss law and may differ.
- This is a learning project, not legal or compliance advice.

## How it was made

The first version of the code, the test questions and this text were written with Claude.
