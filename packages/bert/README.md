# bert

BERT's tokenizer and encoder (Devlin et al., 2018) in Crow on pie's `nn`:
a pretrained encoder shared as a Hugging Face checkpoint is read from its
folder and run as `transformers`' BertModel runs it in eval. It reads BERT
itself and the encoders trained from it — MiniLM, the sentence-transformers
models, BGE, E5.

It is in pie after v0.1.0: until pie's next tag a program reaches it from a
checkout, as a link under its `crow_modules/` named in its crowfile
(`deps = map[bert = 'crow_modules/bert', nn = 'crow_modules/nn']`).

```
use bert, bert.wordpiece

tk = wordpiece.load['bge-small-en-v1.5/vocab.txt'][0]
net = bert.load['bge-small-en-v1.5']                 --- config.json and model.safetensors
b = wordpiece.batch[tk, ['who directed it?', 'a film about dogs']]
h = bert.hidden[net, b.ids, b.mask]                  --- [texts, pieces, width]
e = bert.sentence[net, b.ids, b.mask]                --- [texts, width], each of length 1
```

| | |
|---|---|
| `wordpiece.load[path, uncased]` | the tokenizer of a `vocab.txt` (as the first item of a list) |
| `wordpiece.ids[tk, text, most]` | a text's ids: `[CLS]`, its pieces, `[SEP]` |
| `wordpiece.pieces[tk, text]` | the pieces' ids alone |
| `wordpiece.batch[tk, texts, most]` | several texts as one padded matrix of ids and its mask |
| `wordpiece.shown[tk, ids]` | the pieces of ids as text |
| `bert.load[dir]` | the encoder of a checkpoint's folder |
| `bert.hidden[net, ids, mask]` | every piece's vector after the last layer (`last_hidden_state`) |
| `bert.pooled[net, ids, mask]` | the pooler's output (`pooler_output`) |
| `bert.sentence[net, ids, mask, pool, unit]` | a vector a text: the first piece's (`'cls'`) or the pieces' mean (`'mean'`), of length 1 |

The tokenizer is BertTokenizerFast's: special pieces written in the text
taken whole, control characters dropped, Chinese characters set apart,
accents dropped and the text lowercased for an uncased vocabulary,
punctuation split, then the longest pieces the vocabulary holds. Unicode's
tables (`tables.co`: punctuation, whitespace, control characters,
nonspacing marks, the canonical decompositions) are written from Python's
`unicodedata` by `reference/reference.py`; Hangul's syllables are decomposed
by rule.

`held.co` holds the package to `reference/reference.py`: the ids of
seventeen sentences over bert-base-uncased's vocabulary, exactly (accents,
punctuation, Chinese, Korean, Greek and Cyrillic, special pieces, a word of
120 letters), and a BertModel of two layers' hidden states and pooler output
for a padded batch, to 1e-9. BAAI/bge-small-en-v1.5 (twelve layers, 384
wide) read from its checkpoint answers PyTorch's vectors to 1e-7, the
rounding of its float32 file.

What it does not do:

- **Train the encoder.** Its numbers are the checkpoint's tensors by name,
  with no flat theta for an optimizer: it is read and run. A model that
  trains layers of its own over the encoder's vectors does that with `nn`.
- **A capital sigma ending a word** lowercases to `σ`, as Crow's `lower`
  answers, where the reference answers `ς` (one of the seventeen sentences
  shows it).
- **Token types** other than the first, and the tokenizers of the models
  that are not BERT's (RoBERTa's byte-pair pieces, SentencePiece).
