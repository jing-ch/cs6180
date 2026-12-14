# LoRA prototype: text-to-image generation of labelled SDT depth/thermal images

A reduced version of `../prototype/`: **a LoRA fine-tune of Stable Diffusion 1.5 with label prompts, and no ControlNet.** It fits a Colab Pro budget (about 50–70 compute units on an A100 with the defaults; the speed hasn't been measured yet).

**Question answered here:** can a text-to-image model fine-tuned on SDT produce depth and thermal images that

1. show the pose requested in the prompt (**label fidelity**, notebook 05), and
2. are useful training data for a pose classifier tested on **real** SDT frames (**usefulness**, notebook 06)?

The comparison points are the SDT renders themselves (upper bound) and plain SD 1.5 without the LoRA (zero-shot).

**Not answered:** pose-conditioned vs. text-only generation. Generated images get only a pose-class label, no bounding box or silhouette; see `../doc/05_lora_only.md`.

## Layout

```
lora_prototype/
  sdt/
    config.py        paths (env SDT_DATA / SDT_OUT), fixed encoding ranges, dataset sizes, base model
    colab.py         unpack the split zips from Drive to the Colab machine's local disk
    io.py            raw SDT files, labels, stratified sampling
    encode.py        16-bit mm/°C <-> 8-bit (fixed ranges), 640x480 <-> 512x512 canvas
    captions.py      label -> prompt
    export.py        parquet training data (diffusers format), ImageSet folders (png + metadata.jsonl)
    evaluators.py    ResNet-18 pose classifier: datasets, training, inference
    generate.py      SD 1.5 (+ LoRA) pipeline, one generated image per reference record
    metrics.py       pose agreement, confusion, bootstrap interval, FID / KID
    viz.py           display helpers
  notebooks/
    00_data_overview          splits, boxes, synthetic vs. real, value ranges        CPU
    01_encoding_vae           fixed encoding + SD-VAE round trip in mm / °C          CPU/GPU, no training
    02_export                 parquet for LoRA training, reference sets              CPU
    03_pose_classifier        evaluator: ResNet-18 per modality                     small training
    04_lora_train_generate    LoRA training, generation, zero-shot baseline         GPU (Colab)
    05_label_fidelity         pose agreement: SDT render vs. LoRA vs. zero-shot     inference
    06_downstream             train on SDT render / LoRA / both, test on real       small training
    07_realism                FID / KID vs. real and synthetic                      inference
```

## Data flow

```
SDT train      ─02─> data/train_parquet ─04─> models/lora
SDT validation ─02─> data/eval_reference, data/downstream_reference ─04─> generated/lora_eval, lora_downstream, zeroshot_eval
SDT test       ─02─> data/real_ref
SDT train/val  ─03─> evaluators/pose_{depth,thermal}.pt

05: eval_reference + lora_eval + zeroshot_eval + evaluators   -> results/label_fidelity.csv
06: downstream_reference + lora_downstream -> SDT test        -> results/downstream.csv
07: eval_reference + generated + real_ref                     -> results/realism.csv
```

A *reference set* holds SDT frames together with the prompt for their label. Notebook 04 generates one image per record (same prompt, modality and requested pose, fixed seed), so SDT and generated sets match one to one.

## Running on Google Colab

1. **Data:** on your Mac, zip the splits once. The images are already compressed PNGs, so store them without compression:
   ```bash
   cd ~/SDT && zip -r -0 -q train.zip train && zip -r -0 -q validation.zip validation && zip -r -0 -q test.zip test
   ```
   Upload `train.zip`, `validation.zip` and `test.zip` (about 18 GB) plus the `lora_prototype/` folder to `MyDrive/SDT/`.
2. **Every notebook** starts with the same setup cell. On Colab it mounts Drive, unpacks only the splits that notebook needs to `/content/sdt_data` (fast local disk), and writes all outputs to `MyDrive/SDT/lora_prototype/outputs`. If your Drive folder is different, change `DRIVE` in that cell.
3. **Save compute units:** run 00–03 and 05–07 on a CPU runtime or locally. Only 04 needs a GPU, and 02 can run locally, after which you upload `outputs/data/`.
4. **Notebook 04:** first run with `DATA_NAME = "data_quick"` and `MAX_STEPS = 300` to measure the speed on your GPU, then set the full values. Training resumes from the last checkpoint after a disconnect. Disconnect the runtime when done.

## Running locally

```bash
pip install -r requirements.txt
```

Start Jupyter from `lora_prototype/notebooks/`. Notebook 04 is very slow on a Mac.

## Status

Written, with nothing trained and no notebook run. Checked without notebooks:

- package imports
- the reference-set export and read-back
- a classifier forward pass
- every notebook cell parses

Not tested yet: everything needing `datasets`, `diffusers` or `torchmetrics` (not installed locally), and the training command in 04, which uses the argument names of the official `train_text_to_image_lora.py`.
