"""Evaluate all five checkpoints on the same untouched 64-question Nectar test set."""
import argparse
import csv
import gc
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from LLM.train_gpt2 import choose_device
from LLM.train_rl_v2 import load_pairs, rollout
from LLM.train_rl_v3 import evaluate, validation_score
from LLM.reward_v3 import reward_details_v3

ROOT = Path(__file__).resolve().parent
MODELS = ("gpt2_sft", "gpt2_rl", "gpt2_rl_v2", "gpt2_format_sft", "gpt2_rl_v3")
PROBES = [
    ("What is the capital of France?", "Paris is the capital of France."),
    ("How many days are in a week?", "There are seven days in a week."),
    ("What is machine learning?", "Machine learning enables computers to learn patterns from data and make predictions."),
    ("Why does ice melt at room temperature?", "Ice absorbs heat from warmer surroundings and melts into liquid water when its temperature reaches the melting point."),
    ("What is photosynthesis?", "Plants use sunlight, water and carbon dioxide to produce sugars and release oxygen."),
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", type=Path, default=ROOT/"checkpoints")
    p.add_argument("--test", type=Path, default=ROOT/"data"/"format_qa_balanced"/"test.jsonl")
    p.add_argument("--output", type=Path, default=ROOT/"evaluation")
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--device", choices=["auto","cpu","mps","cuda"], default="auto")
    a=p.parse_args()
    if a.samples<1 or not 16<=a.max_new_tokens<=256:
        p.error("Invalid evaluation options.")
    if a.output.exists() and any(a.output.iterdir()):
        p.error(f"Choose an empty output folder: {a.output}")
    test=load_pairs(a.test)
    if not test:
        p.error("Test dataset is empty.")
    device=choose_device(a.device)
    a.output.mkdir(parents=True,exist_ok=True)
    results={}; all_rows={}; probes={}
    for name in a.models:
        path=a.checkpoints/name
        print(f"Evaluating {name}: {len(test)} greedy + {len(test)*a.samples} sampled generations...",flush=True)
        tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
        tokenizer.pad_token=tokenizer.eos_token
        model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True).to(device).eval()
        metrics,rows=evaluate(model,tokenizer,test,device,a.max_new_tokens,a.samples,a.seed)
        results[name]={"metrics":metrics,"comparison_score":validation_score(metrics)}
        all_rows[name]=rows
        examples=[]
        for question,reference in PROBES:
            _,_,texts,_=rollout(model,tokenizer,question,device,1,a.max_new_tokens,greedy=True)
            examples.append({"question":question,"reference":reference,"completion":texts[0],
                             **reward_details_v3(texts[0],question,reference)})
        probes[name]=examples
        print(json.dumps(results[name]),flush=True)
        # Save incremental results after each model, useful if a long run is interrupted.
        for filename,value in (("metrics.json",results),("test_examples.json",all_rows),("probe_examples.json",probes)):
            (a.output/filename).write_text(json.dumps(value,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
        del model,tokenizer; gc.collect()
        if device.type=="mps": torch.mps.empty_cache()
        elif device.type=="cuda": torch.cuda.empty_cache()
    rows=[]
    for model,r in results.items():
        for mode,m in r["metrics"].items():
            rows.append({"model":model,"mode":mode,"comparison_score":r["comparison_score"],**m})
    with (a.output/"comparison.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    (a.output/"evaluation_config.json").write_text(json.dumps({
        "test_file":str(a.test),"test_questions":len(test),"samples_per_question":a.samples,
        "max_new_tokens":a.max_new_tokens,"seed":a.seed,"device":str(device),
        "models":a.models,"prompt":"Same instruction without fixed demonstration",
        "reward":"v3, same reference-based criteria for all checkpoints",
    },indent=2)+"\n",encoding="utf-8")
    print(f"Complete comparison saved in {a.output}",flush=True)


if __name__=="__main__":
    main()
