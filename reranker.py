"""Second-stage relevance scoring with the on-device Qwen3 causal reranker."""
from functools import lru_cache
from pathlib import Path
from threading import Lock
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


RERANKER_ID = "Qwen/Qwen3-Reranker-0.6B"
CANDIDATE_LIMIT = 12
MODEL_DIR = Path(os.environ.get("RERANKER_DIR", Path(__file__).resolve().parent / "data/Qwen3-Reranker-0.6B"))
_lock = Lock()


@lru_cache(maxsize=1)
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, padding_side="left", local_files_only=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=dtype, local_files_only=True).eval().to(device)
    labels = tokenizer.convert_tokens_to_ids(["no", "yes"])
    suffix = tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    return tokenizer, model, labels, suffix


@torch.inference_mode()
def rerank(question, candidates):
    if not candidates:
        return []
    candidates = candidates[:CANDIDATE_LIMIT]
    scores = []
    with _lock:
        tokenizer, model, labels, suffix = load_model()
        for start in range(0, len(candidates), 4):
            prompts = []
            for source in candidates[start:start+4]:
                document = "\n".join(source[k] for k in ("filename", "title", "loc", "passage"))
                messages = [
                    {"role": "system", "content": "Retrieve passages that answer the question and match its stated constraints."},
                    {"role": "query", "content": question.replace("<|", "< |")},
                    {"role": "document", "content": document.replace("<|", "< |")},
                ]
                prompts.append(tokenizer.apply_chat_template(messages, tokenize=False))
            inputs = tokenizer(prompts, add_special_tokens=False)["input_ids"]
            # Preserve the decision prompt even when a verbose passage exceeds the local budget.
            inputs = [ids if len(ids) <= 2048 else ids[:2048-len(suffix)] + suffix for ids in inputs]
            batch = tokenizer.pad({"input_ids": inputs}, padding=True, return_tensors="pt").to(model.device)
            positions = (batch.attention_mask.cumsum(-1) - 1).clamp_min(0)
            logits = model(**batch, position_ids=positions, use_cache=False, logits_to_keep=1).logits
            yes_probability = logits[:, -1, labels].float().softmax(-1)[:, 1]
            scores.extend(yes_probability.tolist())
    ranked = [dict(source, rerank_score=score) for source, score in zip(candidates, scores)]
    return sorted(ranked, key=lambda source: -source["rerank_score"])[:5]
