# SPS Generative AI — Assignment 5

This project preserves the existing CNN, GAN, Energy-Based Model (EBM), Diffusion, bigram and embedding APIs and adds GPT-2 question answering and reinforcement-learning post-training.

## Quick start (Docker)

The two deployment checkpoints are stored in Git LFS. Install [Git LFS](https://git-lfs.com/) before cloning, then run:

```bash
git clone https://github.com/YixinLiu6091/sps_genai.git
cd sps_genai
git lfs pull
git lfs ls-files
docker build -t sps-assignment5-final .
docker run --rm -p 8001:80 sps-assignment5-final
```

Open http://127.0.0.1:8001/docs. The build downloads Python dependencies and the spaCy English model; inference uses the packaged checkpoints. If using a ZIP download rather than cloning, it may contain LFS pointers instead of the actual weights; use the clone workflow above.

### API endpoints

| Method and path | Model |
|---|---|
| POST `/cnn/predict` | CNN image classifier (multipart image upload) |
| GET `/gan/generate` | GAN |
| GET `/ebm/generate` | EBM |
| GET `/diffusion/generate` | Diffusion |
| POST `/generate_with_llm` | Original GPT-2 SFT |
| POST `/generate_with_rl` | Selected GPT-2 RL V3 |

Example:

```json
{"start_word": "Are all mammals vertebrates?", "length": 96, "mode": "greedy"}
```

The RL API returns the raw generated answer and format checks. The target is an answer beginning with `Answer: `, one paragraph, 5–60 words, and terminal punctuation. The API does not add the prefix or repair the answer.

To run locally instead (Python 3.12 and uv required):

```bash
uv sync
uv run python -m spacy download en_core_web_lg
uv run uvicorn main:app --reload
```

The Docker deployment test can be run from a separate terminal:

```bash
uv run python -m LLM.test_deployment --base-url http://127.0.0.1:8001
```

## Training workflow

The Module 9 activity uses `openai-community/gpt2` and `berkeley-nest/Nectar`. The RL algorithm follows the Module 11 REINFORCE policy-gradient method, supplemented in later experiments by an auxiliary supervised answer loss. The first two RL experiments exposed reward hacking and repeated responses. Balanced data, a supervised format warm-up and explicit anti-copy/repetition rewards were introduced for V3.

The training and evaluation scripts reside in `LLM/`. Training datasets and intermediate checkpoints are intentionally excluded from the deployment repository. To reproduce intermediate experiments, use an empty alternative output directory if a checkpoint already exists; scripts refuse to overwrite nonempty output directories.

```bash
uv run python -m LLM.prepare_data
uv run python -m LLM.train_gpt2 --output LLM/checkpoints/gpt2_sft_reproduced
uv run python -m LLM.train_rl
uv run python -m LLM.train_rl_v2
uv run python -m LLM.prepare_format_data
uv run python -m LLM.prepare_balanced_data
uv run python -m LLM.train_format_sft
uv run python -m LLM.train_rl_v3 --output LLM/checkpoints/gpt2_rl_v3_reproduced
uv run python -m LLM.evaluate_models --output LLM/evaluation_reproduced
```

The default pipeline uses the submitted SFT checkpoint. To reproduce from the regenerated SFT weights, pass its path with `--sft` to the relevant SFT/RL scripts, and use `--source` for V3's warm-up checkpoint. The independent test file is recreated by the balanced data script.

## Evaluation

The five models were evaluated against the same 64 independent Nectar questions using a common prompt (no fixed example), greedy decoding and one stochastic sample per question. The stored `LLM/evaluation/` folder contains complete metrics, generations and the actual six-endpoint Docker test results.

| Model | Greedy format accuracy | Greedy reference relevance | Sampled format accuracy | Sampled reference relevance |
|---|---:|---:|---:|---:|
| SFT | 0% | 0.226 | 0% | 0.111 |
| RL V1 | 3.13% | 0.011 | 46.88% | 0.069 |
| RL V2 | 3.13% | 0.265 | 6.25% | 0.174 |
| Format warm-up | 93.75% | 0.367 | 79.69% | 0.226 |
| RL V3 | 93.75% | 0.416 | 85.94% | 0.286 |

RL V3 was selected for deployment based on its combined validation and test performance. It reduced repeated fixed answers and instruction copying compared with earlier RL runs, but reference-word overlap is a proxy for relevance, not factual accuracy. GPT-2 can still hallucinate, repeat phrases and generate incorrect answers. This is an educational model, not a production knowledge system.

Local Docker smoke test: all six endpoints returned HTTP 200 and passed their response checks. See `LLM/evaluation/docker_test.json`.
