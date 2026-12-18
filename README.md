# Prefix Action Guidance on LIBERO

LIBERO experiments for the paper *Prefix Action Guidance for Training-Free Asynchronous Action Chunking*.

## Installation

```bash
# Create a Python 3.12 environment
conda create -n pag-libero python=3.12 -y
conda activate pag-libero
# Install cmake, a build dependency of egl_probe
conda install -c conda-forge cmake -y
# Install dependencies
pip install -r requirements.txt
# Use EGL for headless rendering
conda env config vars set MUJOCO_GL=egl
conda activate pag-libero
```

## Pre-trained checkpoints and data
`lerobot/smolvla_libero` and `lerobot/pi05_libero_finetuned_v044` on the Hugging Face Hub are SmolVLA and π0.5 policies fine-tuned on LIBERO by LeRobot. These are directly usable with `src/eval_libero.py` and are downloaded on first use. π0.5 loads the PaliGemma tokenizer, a gated model: accept the license of `google/paligemma-3b-pt-224` on Hugging Face and run `hf auth login`.

To download the checkpoints in advance, for example for a machine without internet access:

```bash
hf download lerobot/smolvla_libero
hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct
hf download lerobot/pi05_libero_finetuned_v044
hf download google/paligemma-3b-pt-224
```

The LIBERO tasks, BDDL files and initial states come with the `libero` package. Download the scene assets once:

```bash
echo n | python -c "import libero.libero"  # writes ~/.libero/config.yaml
python -c "from libero.libero.utils.download_utils import download_assets_from_huggingface as get; get()"
```

## Methods

The six methods of the paper, all samplers of `FlowPolicy` in `src/model.py`:

- `naive`: naive asynchronous execution (`action`)
- `te`: temporal ensembling (`te_action`)
- `realtime`: RTC (`realtime_action`)
- `paint`: PAINT (`paint_action`)
- `freebar`: FreeBAR (`freebar_action`)
- `pag`: PAG (`pag_action`)

## Reproduce results
Note that all scripts run on one GPU (`--device`, default `cuda`).

1. Evaluate the policies: `python src/eval_libero.py --model <model> --suite <suite> --output-dir <output-dir>`
    - `<model>` is `smolvla` or `pi05`, and `<suite>` is `libero_spatial`, `libero_object`, `libero_goal` or `libero_10`.
    - By default, every task of the suite is evaluated for 50 episodes, one per LIBERO initial state.
    - By default, the script sweeps the six methods above at inference delay `d` in 5, 10, 15 and 20 and execution horizon `s = 25`, with chunk length `H = 50`. Pairs outside `d <= s <= H - d` are skipped.
    - Results are appended to `<output-dir>/results.csv`, one row per task, with the success rate (`success`), the prefix error (`con`) and the jump at the chunk handoff (`chunk_discontinuity`). To run a subset, pass for example `--methods pag naive --inference-delays 5 10 --task-ids 0`.
2. Measure inference latency: `python src/eval_latency.py --model <model> --output-dir <output-dir>`
    - By default, this times one inference call at batch size 1 for each of the six methods, averaged over 100 calls.
    - Results are appended to `<output-dir>/latency.csv`. To evaluate a method at the delay its own latency causes, pass `d = ceil(2 * latency_ms / 50)` to `--inference-delays` in step 1.

## Acknowledgements

The evaluation loop and the flow sampler follow [real-time-chunking-kinetix](https://github.com/Physical-Intelligence/real-time-chunking-kinetix), the official code of RTC and Training-Time RTC by Physical Intelligence, ported to PyTorch.
Its RTC implementation is our `realtime` baseline.
The policies, environments and processors come from [LeRobot](https://github.com/huggingface/lerobot), and the benchmark is [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).
We thank the authors for releasing their code and checkpoints.
