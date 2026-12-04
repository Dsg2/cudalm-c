"""Write model.q8.safetensors next to a `cudalm hf` export (fp32/bf16 model.safetensors) and check it.

    hf_q8.py <hfdir> [--check]

int8 weight-only, symmetric, one fp32 scale per output row: Linear X.weight -> int8 X.weight + X.weight_scale [rows,1];
embedding and n-gram table per row (token); MoE experts_* [E,rows,cols] -> int8 + experts_*_scale [E,rows,1].
Norms, the router and router_bias stay fp32. Load with
    AutoModelForCausalLM.from_pretrained(dir, trust_remote_code=True, variant="q8")
--check: q8 vs the fp32 model on greedy chat continuations: mean KL, top-1 agreement (fp32 top-2 margin >= 0.1),
greedy token match.
"""
import os, sys
import torch
from safetensors.torch import load_file, save_file

hf = sys.argv[1]
src = load_file(os.path.join(hf, "model.safetensors"))
out = {}
for k, w in src.items():
    w = w.float()
    if w.dim() < 2 or ".router." in k or k.endswith("router_bias"):
        out[k] = w.contiguous()
        continue
    s = (w.abs().amax(-1, keepdim=True) / 127).clamp(min=1e-12)
    out[k] = torch.round(w / s).clamp(-127, 127).to(torch.int8).contiguous()
    out[k[:-len(".weight")] + ".weight_scale" if k.endswith(".weight") else k + "_scale"] = s.contiguous()
dst = os.path.join(hf, "model.q8.safetensors")
save_file(out, dst, metadata={"format": "pt"})
rd = os.path.join(hf, "README.md")
if os.path.exists(rd) and "model.q8.safetensors" not in (t := open(rd, encoding="utf-8").read()):
    open(rd, "a", encoding="utf-8").write(
        "\n`model.q8.safetensors` holds the same model with weight-only int8 (one fp32 scale per output row; norms and the "
        f"router stay fp32), {os.path.getsize(dst) / 2**20:.0f} MiB. Load it with `variant=\"q8\"`:\n\n```python\n"
        "model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, variant=\"q8\")\n```\n")
print(f"wrote {dst}: {os.path.getsize(dst) / 2**20:.1f} MiB (model.safetensors {os.path.getsize(os.path.join(hf, 'model.safetensors')) / 2**20:.1f} MiB)")

if "--check" in sys.argv:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf, trust_remote_code=True)
    m32 = AutoModelForCausalLM.from_pretrained(hf, trust_remote_code=True, dtype=torch.float32).eval()
    m8 = AutoModelForCausalLM.from_pretrained(hf, trust_remote_code=True, variant="q8", dtype=torch.float32).eval()
    assert m8.config.q8 and m8.model.embed_tokens.weight.dtype == torch.int8
    P = ["hi", "What is the capital of France?", "Explain photosynthesis in two sentences.", "Write a haiku about rain.",
         "Give me three tips for studying for an exam.", "How do I boil an egg?", "What is 15 + 10?", "Tell me a joke"]
    kl, agree, nag, match, ntok = 0.0, 0, 0, 0, 0
    with torch.no_grad():
        for p in P:
            ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, return_tensors="pt")
            ids = ids["input_ids"] if not torch.is_tensor(ids) else ids
            g32 = m32.generate(ids, max_new_tokens=64, do_sample=False)
            g8 = m8.generate(ids, max_new_tokens=64, do_sample=False)
            n = min(g32.shape[1], g8.shape[1]) - ids.shape[1]
            match += int((g32[0, ids.shape[1]:ids.shape[1] + n] == g8[0, ids.shape[1]:ids.shape[1] + n]).sum()); ntok += g32.shape[1] - ids.shape[1]
            a, b = m32(g32).logits[0].float().log_softmax(-1), m8(g32).logits[0].float().log_softmax(-1)
            kl += float((a.exp() * (a - b)).sum(-1).mean()) / len(P)
            t2 = a.topk(2, -1).values; ok = (t2[:, 0] - t2[:, 1]) >= 0.1
            agree += int((a.argmax(-1) == b.argmax(-1))[ok].sum()); nag += int(ok.sum())
            print(f"  {p[:40]!r}: q8 -> {tok.decode(g8[0, ids.shape[1]:], skip_special_tokens=True)[:90]!r}")
    print(f"q8 vs fp32: mean KL {kl:.5f}  top-1 agree {100 * agree / nag:.2f}% (margin>=0.1, {nag} pos)  greedy match {100 * match / ntok:.1f}%")
