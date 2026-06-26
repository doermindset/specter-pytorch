import argparse
import pickle

from transformers import AutoTokenizer
from config.config import MODEL_TOKENIZERS

TITLE_FIELDS = {"source_title", "pos_title", "neg_title"}


# --- stub unpickler: reconstruct allennlp objects as inert data holders ---------
class _Stub:
    def __new__(cls, *a, **k):
        o = object.__new__(cls)
        if a:
            o.__dict__["_newargs"] = a
        return o

    def __init__(self, *a, **k):
        if a:
            self.__dict__["_args"] = a
        if k:
            self.__dict__["_kwargs"] = k

    def __setstate__(self, s):
        if isinstance(s, dict):
            self.__dict__.update(s)
        else:
            self.__dict__["_state"] = s

    def __setitem__(self, key, value):
        self.__dict__[key] = value

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: None


_STUB_PREFIXES = ("allennlp", "pytorch_pretrained_bert")


def _make_stub(module, name):
    return type(name, (_Stub,), {"_name": f"{module}.{name}"})


class StubUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith(_STUB_PREFIXES):
            return _make_stub(module, name)
        return super().find_class(module, name)


# --- field extraction -----------------------------------------------------------
def _token_texts(field):
    """Return the list of word-token strings stored in a TextField stub."""
    toks = field.__dict__.get("tokens", []) if hasattr(field, "__dict__") else []
    out = []
    for t in toks:
        na = t.__dict__.get("_newargs")
        out.append(na[0] if na else "")
    return [x for x in out if x is not None]


def _split_title_abstract(field):
    """A *_title field holds `title_words [SEP] abstract_words`."""
    toks = _token_texts(field)
    if "[SEP]" in toks:
        i = toks.index("[SEP]")
        return " ".join(toks[:i]), " ".join(toks[i + 1:])
    return " ".join(toks), ""


def _metadata_value(field):
    return field.__dict__.get("metadata") if hasattr(field, "__dict__") else None


# --- conversion -----------------------------------------------------------------
TITLE_ORDER = ("source_title", "pos_title", "neg_title")
BATCH = 2000  # instances per batched-tokenize / clear_memo flush


def parse_instance(inst):
    """Extract the three (title, abstract) pairs and the non-text fields.
    Tokenization is deferred so it can be batched across many instances."""
    fields = inst.__dict__.get("fields", {})
    pairs, extras = {}, {}
    for key, field in fields.items():
        if key in TITLE_FIELDS:
            pairs[key] = _split_title_abstract(field)
        elif hasattr(field, "__dict__") and "metadata" in field.__dict__:
            extras[key] = _metadata_value(field)  # MetadataField: SHA id, data_source, ...
        else:
            # venue / authors / author_positions -> detokenized text (extra)
            extras[key] = " ".join(_token_texts(field))
    return pairs, extras


def flush_buffer(buffer, tokenizer, pickler):
    """Tokenize every buffered instance in ONE batched call, then dump them.
    A fast tokenizer parallelizes the batch across CPU cores -- far faster than
    the old per-field calls."""
    titles, abstracts = [], []
    for pairs, _ in buffer:
        for key in TITLE_ORDER:
            title, abstract = pairs[key]
            titles.append(title or "")
            abstracts.append(abstract or "")
    enc = tokenizer(titles, abstracts, max_length=512, truncation=True, padding="max_length")
    ids, masks = enc["input_ids"], enc["attention_mask"]
    for i, (_, extras) in enumerate(buffer):
        rec = dict(extras)
        for j, key in enumerate(TITLE_ORDER):
            idx = 3 * i + j
            rec[key.replace("_title", "_title_abstract")] = {
                "input_ids": ids[idx],
                "attention_mask": masks[idx],
            }
        pickler.dump(rec)
    return len(buffer)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/train.pkl")
    ap.add_argument("--output", default="data/train_converted.pkl")
    ap.add_argument("--limit", type=int, default=0, help="convert only first N (0 = all)")
    ap.add_argument("--model", choices=list(MODEL_TOKENIZERS.keys()), default="specter")
    args = ap.parse_args()

    tokenizer_name = MODEL_TOKENIZERS[args.model]
    print(f"loading tokenizer: {tokenizer_name}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)

    read = written = skipped = 0
    buffer = []
    print(f"reading {args.input} -> writing {args.output}"
          + (f"  (limit {args.limit})" if args.limit else ""))
    with open(args.input, "rb") as f_in, open(args.output, "wb") as f_out:
        up = StubUnpickler(f_in)
        pickler = pickle.Pickler(f_out)
        while True:
            try:
                inst = up.load()
            except EOFError:
                break
            read += 1
            try:
                pairs, extras = parse_instance(inst)
            except Exception as e:  # noqa: BLE001
                skipped += 1
                if skipped <= 5:
                    print(f"skip @ read#{read}: {type(e).__name__}: {e}")
                continue
            if not all(k in pairs for k in TITLE_ORDER):
                skipped += 1
                continue
            buffer.append((pairs, extras))

            if len(buffer) >= BATCH:
                written += flush_buffer(buffer, tokenizer, pickler)
                pickler.clear_memo()
                buffer = []
                print(f"{written} written ({read} read, {skipped} skipped)")

            if args.limit and written + len(buffer) >= args.limit:
                break

        if args.limit:
            buffer = buffer[: max(0, args.limit - written)]
        if buffer:
            written += flush_buffer(buffer, tokenizer, pickler)
            pickler.clear_memo()

    print(f"DONE read={read} written={written} skipped={skipped}")


if __name__ == "__main__":
    main()
