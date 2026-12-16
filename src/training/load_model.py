"""One loader for every experiment: fp16 baseline, NF4 base, NF4 base + trained adapter."""
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.training.chat_format import prompt_text

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


def _dtype_kwarg(dtype):
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


def compute_dtype():
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16


def load_tokenizer(model_id=MODEL_ID):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(model_id=MODEL_ID, mode="nf4", adapter_dir=None):
    """mode 'fp16' | 'nf4' | 'adapter' (NF4 base plus the LoRA in adapter_dir). Without a GPU the base stays float32."""
    assert mode in ("fp16", "nf4", "adapter"), mode
    kw = _dtype_kwarg(compute_dtype())
    if torch.cuda.is_available():
        kw["device_map"] = "auto"
        if mode != "fp16":
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute_dtype(), bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    if mode == "adapter":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_dir)
    return model.eval()


def run_generation(model, tok, prompt, max_new_tokens=150):
    """Greedy decoding with the baseline template: text, new tokens, seconds, tokens/s and peak VRAM."""
    inputs = tok(prompt_text(tok, prompt), return_tensors="pt", add_special_tokens=False).to(model.device)
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1, pad_token_id=tok.pad_token_id)
    if cuda:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    new = out[0][inputs["input_ids"].shape[1]:]
    return {"text": tok.decode(new, skip_special_tokens=True).strip(), "new_tokens": int(new.shape[0]),
            "seconds": round(seconds, 3), "tokens_per_sec": round(new.shape[0] / max(seconds, 1e-6), 2),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else 0.0}
