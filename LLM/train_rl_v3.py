"""Third RL run: format warm-up + REINFORCE + strong anti-repetition rewards."""
import argparse
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from LLM.reward_v3 import reward_details_v3
from LLM.train_rl import reinforce_loss, write_json
from LLM.train_rl_v2 import load_pairs, rollout
from LLM.train_format_sft import FormatDataset, select_validation
from LLM.train_gpt2 import Collator, choose_device

ROOT = Path(__file__).resolve().parent


def summarize(rows):
    n = len(rows)
    return {
        "mean_reward": sum(r["reward"] for r in rows)/n,
        "mean_relevance": sum(r["relevance"] for r in rows)/n,
        "format_accuracy": sum(r["format_ok"] for r in rows)/n,
        "prefix_accuracy": sum(r["prefix_ok"] for r in rows)/n,
        "quality_format_accuracy": sum(r["quality_format_ok"] for r in rows)/n,
        "zero_reference_overlap": sum(r["matched_reference_terms"] == 0 for r in rows)/n,
        "distinct_response_rate": len({r["completion"] for r in rows})/n,
        "mean_repeated_ngram_rate": sum(r["repeated_ngram_rate"] for r in rows)/n,
        "instruction_copy_rate": sum(r["instruction_copy"] for r in rows)/n,
        "repeated_prefix_rate": sum(r["repeated_prefix_count"] > 0 for r in rows)/n,
        "count": n,
    }


@torch.no_grad()
def evaluate(model, tokenizer, rows, device, max_new, samples, seed):
    model.eval()
    torch.manual_seed(seed)
    results=[]
    for item in rows:
        for mode,count in (("greedy",1),("sampled",samples)):
            _,_,texts,_ = rollout(model,tokenizer,item["question"],device,count,max_new,mode=="greedy")
            for text in texts:
                results.append({"question":item["question"],"mode":mode,"completion":text,
                                **reward_details_v3(text,item["question"],item["answer"])})
    return {mode:summarize([r for r in results if r["mode"]==mode])
            for mode in ("greedy","sampled")},results


def validation_score(metrics):
    """Prefer valid, relevant, non-repetitive responses, not merely raw reward."""
    def s(m):
        return (0.5*m["quality_format_accuracy"]+0.2*m["format_accuracy"]+
                0.2*m["mean_relevance"]+0.1*m["distinct_response_rate"]-
                0.15*m["mean_repeated_ngram_rate"]-0.1*m["instruction_copy_rate"])
    return 0.6*s(metrics["greedy"])+0.4*s(metrics["sampled"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=ROOT/"checkpoints"/"gpt2_format_sft")
    p.add_argument("--output",type=Path,default=ROOT/"checkpoints"/"gpt2_rl_v3")
    p.add_argument("--data-dir",type=Path,default=ROOT/"data"/"format_qa_balanced")
    p.add_argument("--steps",type=int,default=90)
    p.add_argument("--rollouts",type=int,default=4)
    p.add_argument("--max-new-tokens",type=int,default=96)
    p.add_argument("--eval-size",type=int,default=20)
    p.add_argument("--eval-samples",type=int,default=2)
    p.add_argument("--eval-every",type=int,default=30)
    p.add_argument("--lr",type=float,default=3e-6)
    p.add_argument("--anchor-weight",type=float,default=0.75)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--device",choices=["auto","cpu","mps","cuda"],default="auto")
    a=p.parse_args()
    if (a.rollouts<2 or min(a.steps,a.eval_size,a.eval_samples,a.eval_every)<1
        or not 16<=a.max_new_tokens<=256 or a.lr<=0 or a.anchor_weight<0):
        p.error("Invalid training settings.")
    if a.output.resolve()==a.source.resolve() or (a.output.exists() and any(a.output.iterdir())):
        p.error("Choose a new, empty checkpoint directory.")
    if not (a.source/"config.json").is_file():
        p.error(f"Warm-up checkpoint missing: {a.source}")

    rng=random.Random(a.seed)
    torch.manual_seed(a.seed)
    device=choose_device(a.device)
    print(f"Device: {device}\nStarting checkpoint: {a.source}",flush=True)
    tok=AutoTokenizer.from_pretrained(a.source,local_files_only=True)
    tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(a.source,local_files_only=True).to(device)
    model.eval()
    train=FormatDataset(load_pairs(a.data_dir/"train.jsonl"),tok,a.max_new_tokens)
    validation=FormatDataset(load_pairs(a.data_dir/"validation.jsonl"),tok,a.max_new_tokens)
    held=select_validation(validation.records,a.eval_size,a.seed)
    collate=Collator(tok.eos_token_id)
    print(f"Train: {len(train)} | Validation: {len(validation)} | Generation validation: {len(held)}",flush=True)
    before,before_rows=evaluate(model,tok,held,device,a.max_new_tokens,a.eval_samples,a.seed+1)
    before_score=validation_score(before)
    print("Before RL v3:",json.dumps(before),flush=True)
    torch.manual_seed(a.seed+2)
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,foreach=False)
    history=[]; checks=[]; indices=[]
    best_score=-float("inf"); best_step=None; best_metrics=None; best_rows=None
    updated_steps=0
    for step in range(1,a.steps+1):
        if not indices:
            indices=list(range(len(train)))
            rng.shuffle(indices)
        idx=indices.pop()
        item=train.records[idx]
        seq,mask,texts,n=rollout(model,tok,item["question"],device,a.rollouts,a.max_new_tokens)
        details=[dict(completion=t,**reward_details_v3(t,item["question"],item["answer"])) for t in texts]
        rewards=torch.tensor([r["reward"] for r in details],dtype=torch.float32,device=device)
        optimizer.zero_grad(set_to_none=True)
        pg_value=0.
        updated=rewards.unique().numel()>1
        if updated:
            pg=reinforce_loss(model,seq,mask,n,rewards)/a.max_new_tokens
            if not torch.isfinite(pg):
                raise RuntimeError(f"Non-finite policy loss at {step}")
            pg_value=float(pg.detach().item())
            pg.backward(); del pg
            updated_steps+=1
        anchor_value=0.
        if a.anchor_weight:
            # Preserve instruction following and EOS with the same formatted supervised target.
            batch={k:v.to(device) for k,v in collate([train[idx]]).items()}
            anchor=model(**batch,use_cache=False).loss
            if not torch.isfinite(anchor):
                raise RuntimeError(f"Non-finite anchor loss at {step}")
            anchor_value=float(anchor.detach().item())
            (a.anchor_weight*anchor).backward(); del anchor
        if updated or a.anchor_weight:
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
        history.append({"step":step,**summarize(details),"policy_loss":pg_value,
                        "anchor_loss":anchor_value,"policy_updated":updated})
        if step==1 or step%5==0 or step==a.steps:
            recent=history[-10:]
            def avg(k): return sum(r[k] for r in recent)/len(recent)
            print(f"Step {step:3d}/{a.steps} | reward={avg('mean_reward'):.3f} | "
                  f"format={avg('format_accuracy'):.1%} | relevance={avg('mean_relevance'):.3f} | "
                  f"quality+format={avg('quality_format_accuracy'):.1%} | "
                  f"repeat={avg('mean_repeated_ngram_rate'):.3f}",flush=True)
        if step%a.eval_every==0 or step==a.steps:
            # Evaluation seeds are fixed; restore RNG so validation does not alter training rollouts.
            rng_state=torch.random.get_rng_state()
            cuda_state=torch.cuda.get_rng_state_all() if device.type=="cuda" else None
            mps_state=torch.mps.get_rng_state() if device.type=="mps" and hasattr(torch.mps,"get_rng_state") else None
            print(f"Validation at step {step}...",flush=True)
            metrics,examples=evaluate(model,tok,held,device,a.max_new_tokens,a.eval_samples,a.seed+1)
            torch.random.set_rng_state(rng_state)
            if cuda_state is not None: torch.cuda.set_rng_state_all(cuda_state)
            if mps_state is not None: torch.mps.set_rng_state(mps_state)
            score=validation_score(metrics)
            checks.append({"step":step,"score":score,"metrics":metrics})
            print(f"Validation score={score:.4f} | greedy format={metrics['greedy']['format_accuracy']:.1%} | "
                  f"greedy relevance={metrics['greedy']['mean_relevance']:.3f}",flush=True)
            if score>best_score:
                best_score,best_step,best_metrics,best_rows=score,step,metrics,examples
                a.output.mkdir(parents=True,exist_ok=True)
                model.save_pretrained(a.output); tok.save_pretrained(a.output)
                print(f"Saved best RL candidate (step {step}).",flush=True)
    write_json(a.output/"rl_metrics.json",{
        "algorithm":"REINFORCE with leave-one-out baseline and formatted supervised anchor",
        "starting_checkpoint":str(a.source),"steps":a.steps,"rollouts_per_step":a.rollouts,
        "learning_rate":a.lr,"anchor_weight":a.anchor_weight,"max_new_tokens":a.max_new_tokens,
        "seed":a.seed,"policy_updates":updated_steps,"before":before,"after":best_metrics,
        "validation_score_before":before_score,"validation_score_after":best_score,
        "selected_step":best_step,"validation_checks":checks,"training_history":history,
        "test_set_used":False,
    })
    write_json(a.output/"evaluation_examples.json",{"before":before_rows,"after":best_rows})
    print("Selected RL v3:",json.dumps(best_metrics),flush=True)
    if best_score<=before_score:
        print("NOTE: Selected RL candidate did not improve the warm-up validation score; retain warm-up as deployment candidate.",flush=True)
    print(f"Best RL checkpoint (step {best_step}) saved in: {a.output}",flush=True)


if __name__=="__main__":
    main()
