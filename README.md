# RLHF from Scratch on GPT-2
 
A walk-through implementation of the full RLHF pipeline applied to GPT-2 and the SST-2 sentiment dataset. Each notebook is a self-contained stage; together they reproduce the four steps from the original RLHF papers, plus a DPO variant for comparison.
 
By the end of the pipeline, GPT-2 — which by default produces SST-2-style movie reviews that span the full sentiment range — is shifted into consistently producing positively-toned completions for prompts like `"the movie was"`, `"this film"`, `"the director"`, and `"the plot was"`.
 
## What's in this repo

### Dataset : https://huggingface.co/datasets/stanfordnlp/sst2
 
| Notebook | Stage | What it does |
|---|---|---|
| `1-SFT.ipynb` | Supervised Fine-Tuning | Fine-tunes pretrained GPT-2 on SST-2 so it produces movie-review-style text |
| `2-RM_Training.ipynb` | Reward Model | Trains a GPT-2 + reward head to predict sentiment (positive → high score, negative → low score) |
| `3-RLHF.ipynb` | PPO Fine-Tuning | Uses the reward model to PPO-finetune the SFT model toward positive completions |
| `4-DPO.ipynb` | DPO (alternative) | Achieves the same shift without a reward model or RL, using preference pairs directly |
 
Each notebook ends with a comparison cell that demonstrates the effect of that stage — pretrained vs SFT, untrained RM vs trained RM, SFT vs PPO, SFT vs DPO.
 
## Requirements
 
- Python 3.10+
- GPU strongly recommended (each notebook runs in 5–30 min on a Colab T4; CPU will take hours)
- ~5 GB of disk for the saved checkpoints
Python packages:
 
```
torch
transformers
datasets==3.5.0
numpy
```
 
## Running the pipeline
 
The notebooks are designed to be run **in order**. 
 
### Google Colab
 
1. Open `1-SFT.ipynb` in Colab, run all cells. At the end it saves `sft_model_epoch_1/` and produces `sft_model_epoch_1.zip`. Download the zip.
2. Open `2-RM_Training.ipynb`. Run all cells. At the end it saves `reward_model.pt`. Download it.
3. Open `3-RLHF.ipynb`. Upload both `sft_model_epoch_1.zip` and `reward_model.pt` to the Colab session, then run all cells. At the end it saves `ppo_model_epoch_1.pt`.
4. Open `4-DPO.ipynb`. Upload `sft_model_epoch_1.zip` and `reward_model.pt`, run all cells.
