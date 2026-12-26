"""What the bert package is held to (run from the repository's root:
python3 packages/bert/reference/reference.py).

1. packages/bert/tables.co: the tables the tokenizer reads — the code points
   that are punctuation, whitespace, control characters and nonspacing marks,
   and each character's canonical decomposition with its marks taken out —
   written from what Hugging Face's tokenizers does with each code point (its
   normalizer and its pre-tokenizer asked one at a time), since the Unicode
   it was built with is its own: a character newer than that is no control
   character to it, nor punctuation.
2. reference/data/vocab.txt: bert-base-uncased's vocabulary (30,522 pieces).
3. reference/expected/pieces.txt: the sentences of SENTENCES, each followed
   by the ids Hugging Face's BertTokenizerFast gives it; and small.txt, the
   same of SMALL over data/small.txt, a vocabulary of a few pieces with a
   line of nothing among them.
4. reference/data/tiny: a BertModel of two layers, width 16, four heads,
   drawn from seed 0, as config.json and model.safetensors (float32).
5. reference/expected/tiny.safetensors: that model's last hidden states (its
   numbers run in float64) for
   a padded batch of three sentences, and their ids and mask.
6. reference/data/old: a BertModel of one layer, width 8, drawn from seed 1,
   saved as the first checkpoints were (`bert.` before each name, a norm's
   weight and bias called gamma and beta, no layer_norm_eps in config.json);
   and expected/old.safetensors, what BertModel.from_pretrained makes of it.
"""
import os, json
import tokenizers
import torch
from tokenizers.normalizers import BertNormalizer
from tokenizers.pre_tokenizers import BertPreTokenizer
from transformers import BertTokenizerFast, BertConfig, BertModel
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)


def ranges(test):
    out, start = [], None
    for cp in range(0x110000):
        if not 0xD800 <= cp <= 0xDFFF and test(chr(cp)):
            if start is None:
                start = cp
        elif start is not None:
            out += [start, cp - 1]
            start = None
    if start is not None:
        out += [start, 0x10FFFF]
    return out


CLEANED = BertNormalizer(clean_text=True, handle_chinese_chars=False, strip_accents=False, lowercase=False)
PLAIN = BertNormalizer(clean_text=False, handle_chinese_chars=False, strip_accents=True, lowercase=False)
SPLIT = BertPreTokenizer()


def between(normalizer, c):
    """what the normalizer makes of a character that stands between letters"""
    return normalizer.normalize_str("a" + c + "b")[1:-1]


def is_punct(c):
    return len(SPLIT.pre_tokenize_str("a" + c + "b")) == 3


def is_space(c):
    return between(CLEANED, c) == " "


def is_control(c):
    return between(CLEANED, c) == ""


def is_mark(c):
    return between(PLAIN, c) == ""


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
        d = between(PLAIN, c)
        if d != c and d != "":
            codes.append(cp)
            texts.append([ord(x) for x in d])
    flat, stops = [], [0]
    for t in texts:
        flat += t
        stops.append(len(flat))
    out = ["--- `use bert.tables`: the tables of characters the tokenizer reads, written by",
           f"--- reference/reference.py from what Hugging Face's tokenizers {tokenizers.__version__} does",
           "--- with each code point. A table of ranges is first and last code points,",
           "--- pair after pair, in order.",
           "",
           listed("punctuation", "punctuation: the characters it makes words of their own", ranges(is_punct)),
           listed("spaces", "whitespace: the characters it reads as a space", ranges(is_space)),
           listed("controls", "control characters, private ones among them: the characters it drops", ranges(is_control)),
           listed("marks", "nonspacing marks: the characters it drops where accents are dropped", ranges(is_mark)),
           listed("decomposed", "the characters it takes apart where accents are dropped (Hangul's syllables apart), in order", codes),
           listed("pieces", "the code points each of them leaves, end to end", flat),
           listed("stops", "where each character's start in `pieces`, and the last one's end", stops)]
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
    "one line\u2028another\u2029a third\u00a0end",
    "a face \U0001FAE9 newer than most tables, and \u0378 no character yet",
    "private \ue000use, soft\u00adhyphen, zero\u200bwidth",
    "\U0002B820\U0002B920 of extension E, and none \u2e52 other",
]

SMALL_VOCAB = ["[PAD]", "[UNK]", "[CLS]", "", "[SEP]", "[MASK]", "hello", "world", "##s", "n", "##one"]
SMALL = ["hello worlds", "none", "hello none [MASK] nones"]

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
    small = os.path.join(HERE, "data", "small.txt")
    with open(small, "w") as f:
        f.write("\n".join(SMALL_VOCAB) + "\n")
    for name, asked, texts in (("pieces", tok, SENTENCES), ("small", BertTokenizerFast(small), SMALL)):
        with open(os.path.join(HERE, "expected", name + ".txt"), "w") as f:
            for s in texts:
                f.write(json.dumps(s, ensure_ascii=True) + "\n")
                f.write(" ".join(str(i) for i in asked(s)["input_ids"]) + "\n")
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
    old_checkpoint()
    print("done", enc["input_ids"].shape)


def old_checkpoint():
    torch.manual_seed(1)
    cfg = BertConfig(vocab_size=12, hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
                     intermediate_size=16, max_position_embeddings=8)
    old = os.path.join(HERE, "data", "old")
    os.makedirs(old, exist_ok=True)
    json.dump({k: getattr(cfg, k) for k in ("hidden_size", "num_hidden_layers", "num_attention_heads",
                                            "intermediate_size", "hidden_act", "vocab_size",
                                            "max_position_embeddings")},
              open(os.path.join(old, "config.json"), "w"))
    save_file({"bert." + k.replace("LayerNorm.weight", "LayerNorm.gamma").replace("LayerNorm.bias", "LayerNorm.beta"):
               v.contiguous() for k, v in BertModel(cfg).state_dict().items()}, os.path.join(old, "model.safetensors"),
              metadata={"format": "pt"})
    model = BertModel.from_pretrained(old).eval().double()
    ids = torch.tensor([[2, 6, 7, 8, 4], [2, 9, 4, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=mask)
    h, m = out.last_hidden_state, mask.double()[..., None]
    save_file({"ids": ids.double(), "mask": mask.double(), "hidden": h.contiguous(),
               "pooled": out.pooler_output.contiguous(), "first": h[:, 0].contiguous(),
               "mean": ((h * m).sum(1) / m.sum(1)).contiguous()},
              os.path.join(HERE, "expected", "old.safetensors"))


main()
