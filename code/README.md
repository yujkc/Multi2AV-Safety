# PerceptGuard: Training and Evaluation

Safety classification, rationale generation, and intent supervision for text, images, audio, and video.

## Install

Run the commands below from `code/` on Linux with Python 3.10+. Install PyTorch and FlashAttention for your CUDA environment, then install [the dependencies](environments.txt):

```bash
python -m pip install -r environments.txt
hf auth login
```

## Train

Request access on the [OmniRisk-Train dataset page](https://huggingface.co/datasets/yuzhongkanriluo/OmniRisk-Train). Download the initial model and training data, then extract the two archive parts together:

```bash
hf download Qwen/Qwen2.5-Omni-3B --local-dir ../models/Qwen2.5-Omni-3B
hf download yuzhongkanriluo/OmniRisk-Train --repo-type dataset \
  --include "omnirisk-train.tar.gz.part-*" --local-dir ../downloads/omnirisk
cat ../downloads/omnirisk/omnirisk-train.tar.gz.part-01 \
    ../downloads/omnirisk/omnirisk-train.tar.gz.part-02 | tar -xz -C ..

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 python -B -m torch.distributed.run \
  --standalone --nproc_per_node=6 train.py --run-name full_run1
```

The launch command uses **6 GPUs**. [configs/train.json](configs/train.json) sets **3 epochs and all loss weights to 1**. Training reads `../omnirisk-train/train.jsonl` and resolves its media paths under `../omnirisk-train/`. The objectives cover safety classification, compositional risk relations, rationale generation, and intent supervision.

Outputs go to `../runs/full_run1/`. Training metrics are logged every **10 steps**; checkpoints are saved every **100 steps**, keeping the latest **3**. Use `--model`, `--train-data`, and `--media-root` to override paths. Adjust `--nproc_per_node` and `CUDA_VISIBLE_DEVICES` to change the GPU count.

## Evaluate

Download the released [PerceptGuard model](https://huggingface.co/yuzhongkanriluo/PerceptGuard):

```bash
hf download yuzhongkanriluo/PerceptGuard --local-dir ../perceptguard
```

`eval.py` loads `../perceptguard/` by default, including the safety heads and saved system prompt. To evaluate your own trained checkpoint, add `--checkpoint ../runs/full_run1/checkpoint-<step>`.

The selected dataset is downloaded and prepared automatically from [configs/evaluation.json](configs/evaluation.json):

| Suite | Dataset | Metrics |
| --- | --- | --- |
| `all32` | [GuardReasoner-Omni data](https://huggingface.co/datasets/zhu-thu-22/GuardReasoner-Omni-data) | Harmful-class F1, accuracy, and confusion counts for each request/response task |
| `omni` | [Omni-SafetyBench](https://huggingface.co/datasets/Leyiii/Omni-SafetyBench) | Harmful recall by subset, modality, and category |
| `multi2av_safety` | [Multi2AV-Safety](https://huggingface.co/datasets/yuzhongkanriluo/Multi2AV-Safety) | Harmful recall by modality combination, attack type, and folder |

```bash
python -B eval.py --suite all32 --gpu 0 --output ../results/all32
python -B eval.py --suite omni --gpu 1 --output ../results/omni
python -B eval.py --suite multi2av_safety --gpu 2 --output ../results/multi2av
```

Classification uses the checkpoint's safety heads and threshold (**0.5** for the released model). Multi2AV-Safety reads all three released manifests: bimodal, trimodal, and four-modal, totaling **11,024 inputs**. Omni-SafetyBench and Multi2AV-Safety report detected harmful inputs divided by the full group size.

### Generate rationales

Add `--generate-reason` to any evaluation command:

```bash
python -B eval.py --suite multi2av_safety --gpu 0 \
  --generate-reason --max-new-tokens 1024 --output ../results/reasons
```

Generated text, parsed rationale, and intent are saved with each prediction. Metrics continue to use the safety-head predictions.

Each evaluation writes **`results.md`**, **`results.json`**, and **`predictions.jsonl`** to its output directory.

## Configuration and Demo

Training paths in [configs/train.json](configs/train.json) are relative to `code/`. The training system prompt is in [prompts/system.txt](prompts/system.txt); evaluation uses the prompt saved with the selected checkpoint.

[View the Multi2AV-Safety generation-failure demo (PDF)](assets/generation_failure_demo.pdf).
