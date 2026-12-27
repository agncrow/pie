# retrieval

Text retrieval written in Crow, held to scikit-learn and rank_bm25 to the
last digit: the words of a text as `TfidfVectorizer`'s default tokenizer
reads them, TF-IDF weights with the smoothed idf and l2-normalised rows,
the cosine of two rows, and BM25 as `BM25Okapi` scores it (k1 = 1.5,
b = 0.75, a negative idf floored at a quarter of the average). Each
answers the same in `crow run -i` and `crow run`, and the same double as
the reference — `reference/reference.py` wrote what the references
compute for a corpus of twenty-four documents and eight queries, and
`held.co` holds the package to it.

```
deps = map[retrieval = 'github.com/agncrow/pie/packages/retrieval@v0.1.0']
```

`crow install` checks the package out into `crow_modules/retrieval`, and
`crow.lock` pins the commit it took and the hash of the files it
installed. A program imports the parts it uses:

```
use retrieval.words, retrieval.tfidf, retrieval.bm25
```

## The parts

`words` — `tokens[text]` is the lowered text's runs of two or more
letters, numbers or underscores, of any script (scikit-learn's
`(?u)\b\w\w+\b`); `counts[toks]`
a map from each word to how often it occurs; `vocab[docs]` every word of
the tokenised documents, once, sorted; `first_seen[docs]` the same in the
order first met; `frequencies[docs]` in how many documents each occurs.

`tfidf` — `idf[docs, vocabulary]` the smoothed idf of each word,
`ln[(1 + n) / (1 + df)] + 1` (the vocabulary may be one of your own, as
`TfidfVectorizer(vocabulary=…)` takes it: a word no document holds has a
df of 0, and a document's word it lacks counts for nothing);
`rows[docs, vocabulary, idfs]` the fitted
documents' rows over the vocabulary, each count times its idf, each row
divided by the root of its sum of squares; `weights[toks, vocabulary,
idfs]` one row for a text transformed afterwards, a query; `cosine[a, b]`
the dot of two rows. The sums run with a fused multiply-add (`fma`), as
the reference's compiled loops run them, and in the reference's order: a
transformed row and a dot in the vocabulary's order, a fitted row in the
order the corpus first met its words (the reference sorts a fitted row's
cells by the index a word had before the vocabulary was sorted). Summed
plainly, or in the other order, a third of the weights differed in the
last digit.

A vocabulary that names a word twice, as many idfs as it does not have
words, and a cosine of rows over two vocabularies are errors of kind
`'retrieval'`.

`bm25` — `build[docs]` the index: each document's words counted, the
documents' lengths, the average length, and each word's idf,
`ln[n - df + 0.5] - ln[df + 0.5]`,
a negative one replaced by 0.25 times the average (summed in the order
first seen, as the reference sums it); `scores[index, query]` a tokenised
query's score against every document, word by word in the reference's
order of operations; `top[scores, n]` the n best documents, an earlier one
first between equals (the reference leaves equals to its sort; the corpus
has none in its top three).

## Held to the references

```
crow test --packages retrieval             # held.co: every number the same; the example in both modes
crow run -i packages/retrieval/example.co  # the package at work, interpreted
crow run packages/retrieval/example.co     # and compiled
```

`reference/reference.py` (scikit-learn 1.9, rank_bm25 0.2.2, numpy 2.5)
rewrites `reference/data/*.csv` and `reference/expected/*.csv`; floats
are written as Python prints them, the shortest text that reads back to
the same double, so a cell Crow reads is the reference's double and the
comparison is `eq`, not a tolerance.
