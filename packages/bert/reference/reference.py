"""What the bert package is held to (run from the repository's root:
python3 packages/bert/reference/reference.py).

1. packages/bert/tables.co: Unicode's tables the tokenizer reads — the code
   points that are punctuation, whitespace, control characters and
   nonspacing marks, and each character's canonical decomposition with its
   marks taken out — written from Python's unicodedata.
2. reference/data/vocab.txt: bert-base-uncased's vocabulary (30,522 pieces).
3. reference/expected/pieces.txt: the sentences of SENTENCES, each followed
   by the ids Hugging Face's BertTokenizerFast gives it.
4. reference/data/tiny: a BertModel of two layers, width 16, four heads,
   drawn from seed 0, as config.json and model.safetensors (float32).
5. reference/expected/tiny.safetensors: that model's last hidden states (its
   numbers run in float64) for
   a padded batch of three sentences, and their ids and mask.
"""
import os, sys, json, unicodedata
import torch
from transformers import BertTokenizerFast, BertConfig, BertModel
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)


def ranges(test):
    out, start = [], None
    for cp in range(0x110000):
        if test(chr(cp)):
            if start is None:
                start = cp
        elif start is not None:
            out += [start, cp - 1]
            start = None
    if start is not None:
        out += [start, 0x10FFFF]
    return out


def is_punct(c):
    cp = ord(c)
    if 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126:
        return True
    return unicodedata.category(c).startswith("P")


def is_space(c):
    return c in " \t\n\r" or unicodedata.category(c) == "Zs"


def is_control(c):
    if c in "\t\n\r":
        return False
    return unicodedata.category(c).startswith("C")


def is_mark(c):
    return unicodedata.category(c) == "Mn"


def listed(name, doc, xs):
    lines = [f"--- {doc}", f"fn {name}[]", "    out = []"]
    for i in range(0, len(xs), 400):
        lines.append("    out = concat[out, [" + ", ".join(str(x) for x in xs[i:i + 400]) + "]]")
    lines.append("    return out")
    return "\n".join(lines) + "\n"


def tables():
    codes, texts = [], []
    for cp in range(0x110000):
        if 0xAC00 <= cp <= 0xD7A3 or 0xD800 <= cp <= 0xDFFF:
            continue                                     # Hangul is decomposed by rule
        c = chr(cp)
        d = unicodedata.normalize("NFD", c)
        if d != c:
            codes.append(cp)
            texts.append([ord(x) for x in d if not is_mark(x)])
    flat, stops = [], [0]
    for t in texts:
        flat += t
        stops.append(len(flat))
    out = [f"--- `use bert.tables`: Unicode {unicodedata.unidata_version}'s tables the tokenizer reads, written by",
           "--- reference/reference.py from Python's unicodedata. A table of ranges is",
           "--- first and last code points, pair after pair, in order.",
           "",
           listed("punctuation", "punctuation: ASCII's and the general categories P*", ranges(is_punct)),
           listed("spaces", "whitespace: space, tab, the line ends and the category Zs", ranges(is_space)),
           listed("controls", "control characters: the categories C*, but tab and the line ends", ranges(is_control)),
           listed("marks", "nonspacing marks: the category Mn", ranges(is_mark)),
           listed("decomposed", "the characters with a canonical decomposition (Hangul's syllables apart), in order", codes),
           listed("pieces", "the code points of every decomposition end to end, its marks taken out", flat),
           listed("stops", "where each character's decomposition starts in `pieces`, and the last one's end", stops)]
    open(os.path.join(PKG, "tables.co"), "w").write("\n".join(out))
    print("tables:", len(codes), "decompositions")


SENTENCES = [
    "what movies are about [MASK]",
    "The quick brown fox jumps over the lazy dog.",
    "Hello, World! It's 3.14 o'clock -- isn't it?",
    "Zoë Kravitz starred in Kimi; Penélope Cruz in Volver (2006).",
    "naïve café résumé ångström Ærøskøbing straße",
    "unbelievably antidisestablishmentarianism supercalifragilisticexpialidocious",
    "東京は日本の首都です。 Tokyo is Japan's capital",
    "한국어 텍스트 and 中文 mixed",
    "tabs\tand\nnewlines\r\nand   spaces",
    "email@example.com costs $5.00 (50% off) #deal",
    "İstanbul and ǅ and ﬁnd Ω ω ς",
    "[CLS] already [SEP] marked [PAD] text [UNK]",
    "a" * 120 + " short",
    "Ελληνικά Русский язык ünïcödé ñandú",
    "which person directed the films acted by the actors in [MASK]",
    "ΣΟΦΟΣ λόγος",
    "",
]

BATCH = ["what movies are about [MASK]",
         "The quick brown fox jumps over the lazy dog.",
         "who directed it?"]


def main():
    tables()
    tok = BertTokenizerFast.from_pretrained("bert-base-uncased")
    vocab = sorted(tok.vocab.items(), key=lambda kv: kv[1])
    with open(os.path.join(HERE, "data", "vocab.txt"), "w") as f:
        for w, _ in vocab:
            f.write(w + "\n")
    with open(os.path.join(HERE, "expected", "pieces.txt"), "w") as f:
        for s in SENTENCES:
            f.write(json.dumps(s, ensure_ascii=True) + "\n")
            f.write(" ".join(str(i) for i in tok(s)["input_ids"]) + "\n")
    torch.manual_seed(0)
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=2, num_attention_heads=4,
                     intermediate_size=32, max_position_embeddings=64)
    model = BertModel(cfg).eval()
    tiny = os.path.join(HERE, "data", "tiny")
    os.makedirs(tiny, exist_ok=True)
    json.dump({k: getattr(cfg, k) for k in ("hidden_size", "num_hidden_layers", "num_attention_heads",
                                            "intermediate_size", "layer_norm_eps")},
              open(os.path.join(tiny, "config.json"), "w"))
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, os.path.join(tiny, "model.safetensors"))
    model = model.double()                               # the file's float32 numbers, run in float64
    enc = tok(BATCH, padding=True, return_tensors="pt")
    with torch.no_grad():
        out = model(**enc)
    save_file({"ids": enc["input_ids"].double(), "mask": enc["attention_mask"].double(),
               "hidden": out.last_hidden_state.contiguous(), "pooled": out.pooler_output.contiguous()},
              os.path.join(HERE, "expected", "tiny.safetensors"))
    print("done", enc["input_ids"].shape)


main()
