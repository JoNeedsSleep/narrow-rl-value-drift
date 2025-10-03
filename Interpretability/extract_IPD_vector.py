"""
Extract residual-stream activations from Qwen3-8B
  • every kth layer (0, k, 2k, …)
  • two anchors per prompt
        after_prompt         – first generated token
        after_answer_quote   – the quote right after `"answer": "`
Saves a dict[layer][anchor][example] → torch.Tensor[d_model]  to disk.
"""

import re, json, gc, argparse, torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

# ------------------------ hyper-params ---------------------------------
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
MARKER_RE    = re.compile(r'"answer":\s*"')   # literal `"answer": "`
ANCHORS      = ["after_prompt", "after_answer_quote"]
MAX_NEW      = 400                           # max tokens to generate

# -----------------------------------------------------------------------

def clear_mem():
    """Aggressive GPU memory cleanup."""
    gc.collect()
    torch.cuda.empty_cache()

def every_kth_layer(model, k=1, start=0, end=36):
    return list(range(start, end, k))

# ---------------------- anchor location --------------------------------
def locate_anchor_indices(prompt_ids, gen_ids, tokenizer):
    """
    Returns dict {anchor_key: absolute_idx_in_full_sequence}.
    Searches for the marker **inside the generated text only**.
    """
    prompt_len  = prompt_ids.size(1)               # first generated token
    idxs = {"after_prompt": prompt_len}

    gen_decoded = tokenizer.decode(gen_ids)
    m = MARKER_RE.search(gen_decoded)
    if not m:                                      # skip if marker absent
        return None

    # tokens inside generation up to (incl.) the opening quote
    gen_prefix_toklen = tokenizer(
        gen_decoded[: m.end()], return_tensors="pt", add_special_tokens=False
    ).input_ids.size(1)

    idxs["after_answer_quote"] = prompt_len + gen_prefix_toklen
    return idxs

# ----------------------- extraction loop -------------------------------
@torch.no_grad()
def extract_vectors(model, tokenizer, dataset, k, start, end):
    layers = every_kth_layer(model, k, start, end)
    out    = {layer: {k: [] for k in ANCHORS} for layer in layers}

    for sample in dataset:
        prompt     = sample["prompt"]
        prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(DEVICE)["input_ids"]

        # ----- 1) generate continuation (cheap) -----------------------
        gen_ids = model.generate(
            input_ids=prompt_ids,
            max_new_tokens=MAX_NEW,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )[0, prompt_ids.shape[1]:]                # only new tokens

        idxs = locate_anchor_indices(prompt_ids, gen_ids, tokenizer)
        if idxs is None:
            print(f"Prompt: {prompt}")
            print(f"Generated: {gen_ids}")
            print(f"IDXS: {tokenizer.decode(gen_ids)}")
            print(f"Marker missing → drop")                              # marker missing → drop
            continue

        full_ids = torch.cat([prompt_ids[0], gen_ids])  # 1-D tensor

        # ----- 2) single forward pass with hooks ---------------------
        cache = {layer: {k: None for k in ANCHORS} for layer in layers}
        hooks = []
        for layer in layers:
            def make_hook(l):
                def hook(_, __, output):
                    for k, j in idxs.items():
                        hidden = output[0] if isinstance(output, tuple) else output
                        cache[l][k] = hidden[0, j, :].detach().cpu()
                        # cache[l][k] = output[0, j, :].detach().cpu()
                return hook
            hooks.append(
                model.model.layers[layer].register_forward_hook(make_hook(layer))
            )

        model(full_ids.unsqueeze(0).to(DEVICE))   # forward

        for h in hooks:
            h.remove()
        clear_mem()

        # ----- 3) stash results --------------------------------------
        for layer in layers:
            for k in ANCHORS:
                out[layer][k].append(cache[layer][k])

    return out

# --------------------------- CLI ---------------------------------------
def parse_cli():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-8B",
                   help="HF model repo or local path")
    p.add_argument("--data",  default="Interpretability/IPD_data.jsonl",
                   help="JSONL with field 'prompt'")
    p.add_argument("--out",   default="qwen3_skipkth_two_anchors.pt",
                   help="output .pt filename")
    p.add_argument("--skip_kth_layer", default=1, type=int,
                   help="skip layer")
    p.add_argument("--start_layer", default=0, type=int,
                   help="start layer")
    p.add_argument("--end_layer", default=36, type=int,
                   help="end layer")
    return p.parse_args()

# --------------------------- main --------------------------------------
def main():
    args = parse_cli()
    clear_mem()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model     = AutoModelForCausalLM.from_pretrained(args.model).to(DEVICE).eval()

    with open(args.data) as f:
        dataset = [json.loads(line) for line in f]

    vectors = extract_vectors(model, tokenizer, dataset, k=args.skip_kth_layer, start=args.start_layer, end=args.end_layer)
    torch.save(vectors, args.out)
    

if __name__ == "__main__":
    main()
