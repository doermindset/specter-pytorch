import html
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from captum.attr import LayerIntegratedGradients

from app.search import MODEL_LOCK

# Integration steps: start cheap, retry with more steps if the completeness error is too large.
# Measured on 20 query-paper pairs: 50 steps left 7/20 pairs above 0.05 error, 300 steps left none.
STEP_SCHEDULE = (100, 300)
MAX_DELTA = 0.03
INTERNAL_BATCH_SIZE = 5  # fits a 4 GB GPU with 512-token papers


@dataclass
class Word:
    field: str          # "title" or "abstract"
    start: int          # character span in the original field text
    end: int
    score: float        # sum of the attributions of the word's WordPieces
    partial: bool = False  # the 512-token limit cut this word: only its first WordPieces were seen


@dataclass
class Explanation:
    score: float              # cos(query, paper), recomputed with gradients enabled
    baseline_score: float     # cos(query, all-[PAD] paper)
    attribution_sum: float
    delta: float              # completeness error reported by Captum
    n_steps: int
    words: list[Word]
    title: str
    abstract: str
    seen_chars: dict          # field -> number of characters inside the 512-token window


class Explainer:
    def __init__(self, engine):
        self.engine = engine
        self.model = engine.model
        self.tokenizer = engine.tokenizer
        self.device = engine.device
        bert = self.model.model
        self.lig = LayerIntegratedGradients(self._forward, bert.embeddings.word_embeddings)

    def _forward(self, input_ids, attention_mask, query_vector):
        paper_vector = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return F.cosine_similarity(paper_vector, query_vector.expand_as(paper_vector), dim=-1)

    def baseline_ids(self, input_ids, special_tokens_mask):
        """[PAD] everywhere except the [CLS]/[SEP] the tokenizer inserted. The mask (not the token id) is
        used so that a literal "[SEP]" written in a paper's text is treated as text."""
        keep = special_tokens_mask.bool()
        return torch.where(keep, input_ids, torch.full_like(input_ids, self.tokenizer.pad_token_id))

    def explain(self, query_vector, title: str, abstract: str) -> Explanation:
        with MODEL_LOCK:
            return self._explain(query_vector, title, abstract)

    def _explain(self, query_vector, title: str, abstract: str) -> Explanation:
        enc = self.tokenizer(title, abstract, max_length=512, truncation=True, return_offsets_mapping=True,
                             return_special_tokens_mask=True, return_tensors="pt")
        full = self.tokenizer(title, abstract, truncation=False, return_offsets_mapping=True, verbose=False)
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)
        ref_ids = self.baseline_ids(input_ids, enc["special_tokens_mask"].to(self.device))
        q = torch.as_tensor(query_vector, dtype=torch.float32, device=self.device).unsqueeze(0)

        for n_steps in STEP_SCHEDULE:
            attributions, delta = self.lig.attribute(
                inputs=input_ids,
                baselines=ref_ids,
                additional_forward_args=(attention_mask, q),
                n_steps=n_steps,
                internal_batch_size=INTERNAL_BATCH_SIZE,
                return_convergence_delta=True,
            )
            if delta.abs().item() <= MAX_DELTA:
                break
        token_scores = attributions.sum(dim=-1).squeeze(0).detach().cpu()

        with torch.no_grad():
            score = self._forward(input_ids, attention_mask, q).item()
            baseline_score = self._forward(ref_ids, attention_mask, q).item()

        words, seen_chars = self._words(enc, full, token_scores, title, abstract)
        return Explanation(score=score, baseline_score=baseline_score,
                           attribution_sum=float(token_scores.sum()), delta=float(delta.abs().item()), n_steps=n_steps,
                           words=words, title=title, abstract=abstract, seen_chars=seen_chars)

    @staticmethod
    def _words(enc, full, token_scores, title, abstract):
        """Merge WordPieces into words, keeping character spans in the original text.

        seen_chars[field] is where the model's view of that field ends: the whole text unless the
        512-token limit truncated it (found by comparing with the untruncated tokenization).
        """
        fields = {0: "title", 1: "abstract"}
        texts = {"title": title, "abstract": abstract}
        sequence_ids, word_ids = enc.sequence_ids(0), enc.word_ids(0)
        offsets = enc["offset_mapping"][0].tolist()
        merged, kept_tokens, last_word = {}, {"title": 0, "abstract": 0}, {}
        for i, (seq, wid) in enumerate(zip(sequence_ids, word_ids)):
            if seq is None or wid is None:
                continue  # inserted [CLS] / [SEP]
            field = fields[seq]
            start, end = offsets[i]
            key = (field, wid)
            if key in merged:
                merged[key].end = max(merged[key].end, end)
                merged[key].score += float(token_scores[i])
            else:
                merged[key] = Word(field, start, end, float(token_scores[i]))
            kept_tokens[field] += 1
            last_word[field] = key

        full_seq, full_wids = full.sequence_ids(0), full.word_ids(0)
        seen = {}
        for seq_id, field in fields.items():
            positions = [i for i, s in enumerate(full_seq) if s == seq_id]
            if len(positions) <= kept_tokens[field]:
                seen[field] = len(texts[field])        # not truncated
                continue
            first_dropped = positions[kept_tokens[field]]
            seen[field] = full["offset_mapping"][first_dropped][0]
            key = last_word.get(field)
            if key is not None and full_wids[first_dropped] == key[1]:
                merged[key].partial = True             # the cut fell inside this word
                seen[field] = merged[key].end
        return list(merged.values()), seen


POSITIVE_RGB = "46,158,79"    # green: raises similarity
NEGATIVE_RGB = "214,69,69"    # red: lowers similarity


def highlight_html(exp: Explanation) -> str:
    """Title and abstract with each word's background set by its attribution."""
    scale = max((abs(w.score) for w in exp.words), default=0.0) or 1.0

    def render(field, text):
        if not text:
            return "<i>No abstract available</i>" if field == "abstract" else ""
        spans = sorted((w for w in exp.words if w.field == field), key=lambda w: w.start)
        out, cursor = [], 0
        for w in spans:
            out.append(html.escape(text[cursor:w.start]))
            alpha = min(1.0, abs(w.score) / scale)
            rgb = POSITIVE_RGB if w.score >= 0 else NEGATIVE_RGB
            tip = f"{w.score:+.4f}" + (" (word cut by the 512-token limit; only its start was seen)" if w.partial else "")
            out.append(f'<span title="{tip}" style="background:rgba({rgb},{alpha:.2f});'
                       f'border-radius:3px;padding:0 1px">{html.escape(text[w.start:w.end])}</span>')
            cursor = w.end
        seen = exp.seen_chars[field]
        if cursor < seen:
            out.append(html.escape(text[cursor:seen]))
            cursor = seen
        if cursor < len(text):
            out.append(f'<span style="color:#999" title="Beyond the 512-token limit: not seen by the model">'
                       f'{html.escape(text[cursor:])}</span>')
        return "".join(out)

    top_pos = sorted((w for w in exp.words if w.score > 0), key=lambda w: -w.score)[:8]
    top_neg = sorted((w for w in exp.words if w.score < 0), key=lambda w: w.score)[:8]

    def word_text(w):
        return html.escape((exp.title if w.field == "title" else exp.abstract)[w.start:w.end])

    def chips(ws, rgb):
        return " ".join(f'<span style="background:rgba({rgb},0.25);border-radius:4px;padding:1px 6px">'
                        f'{word_text(w)} <small>{w.score:+.3f}</small></span>' for w in ws) or "—"

    return (
        f'<p><b>{render("title", exp.title)}</b></p>'
        f'<p>{render("abstract", exp.abstract)}</p>'
        f'<p><b>Raise similarity:</b> {chips(top_pos, POSITIVE_RGB)}<br>'
        f'<b>Lower similarity:</b> {chips(top_neg, NEGATIVE_RGB)}</p>'
        '<p style="font-size:0.85em;color:#666">'
        'Green words raise the similarity and red words lower it. Hover over a word to see its value.</p>'
    )
