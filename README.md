# ✨DeCo✨

**This is an official PyTorch implementation for "DeCo: Zero-Shot Industrial Anomaly Generation Through Decoupling and Recoupling" (ECCV 2026).**

Authors:
[Shilei Zeng](https://github.com/ShileiZeng) | [Xurui Li](https://github.com/xrli-U) | Yaohan Tang | [Yu Zhou](https://github.com/zhouyu-hust)

Institution: School of Electronic Information and Communications, Huazhong University of Science and Technology

### 🧐 [Springer](https://link.springer.com/chapter/10.1007/978-3-032-37135-5_37) | [arXiv](https://arxiv.org/abs/2608.07904)

<a name="all_catalogue"></a>

## 📖 Catalogue

* <a href='#abstract'>1. Abstract</a>
* <a href='#environment-setup'>2. Environment setup</a>
* <a href='#data-and-pretrained-models'>3. Data and pretrained models</a>
  * <a href='#data-mvtec-ad'>MVTec AD</a>
  * <a href='#data-visa'>VisA</a>
  * <a href='#product-foreground-masks'>Product foreground masks</a>
  * <a href='#stable-diffusion-3-medium'>Stable Diffusion 3 Medium</a>
* <a href='#run-deco'>4. Run DeCo</a>
  * <a href='#sh_train_product'>Train P-LoRA</a>
  * <a href='#sh_train_anomaly'>Train A-LoRA</a>
  * <a href='#sh_prepare_masks'>Prepare conditional masks</a>
  * <a href='#sh_infer'>Inference</a>
* <a href='#downstream-segmentation-tasks'>5. Downstream segmentation tasks</a>
* <a href='#results-of-downstream-anomaly-detection'>6. Results of downstream anomaly detection</a>
* <a href='#citation'>7. Citation</a>
* <a href='#acknowledgements'>8. Acknowledgements</a>
* <a href='#license'>9. License</a>

<a name="abstract"></a>

## 👇 Abstract <a href='#all_catalogue'>[Back to Catalogue]</a>

Industrial anomaly inspection is severely hindered by the scarcity of real anomalous data. Zero-shot industrial anomaly generation addresses this by generating anomalies on specific products without requiring any of their real anomalous images. However, existing methods suffer from two critical limitations, i.e., inaccurate anomaly information acquisition and uncontrolled anomaly-product fusion. To overcome these challenges, we propose DeCo, which decouples the anomaly structure from its source product, and explicitly recouples it with the normal textures of the target product. During anomaly information acquisition, Dual-Routing Flow (DR-Flow) binds the texture-invariant anomaly structure to an abnormal token, while a parallel constraint, Product-Invariant Flow (PI-Flow), prevents the abnormal token from binding the source product. During anomaly-product fusion, we propose a hybrid injection to recouple the acquired anomaly structure with the target product, and Product Compatibility Correction (PCC) to compensate for the incompatibility between the acquired anomaly structure and the product. Extensive experiments demonstrate that DeCo establishes a new state-of-the-art. Training downstream detection models on our generated data yields massive pixel AP improvements of 5.1% on MVTec AD and 8.2% on VisA. 

![Training pipeline of DeCo](assets/pipeline.png)

<a name="environment-setup"></a>

## 🎯 Environment setup <a href='#all_catalogue'>[Back to Catalogue]</a>

### Environment

- Linux with an NVIDIA GPU
- Python 3.9
- CUDA 12.8
- PyTorch 2.8.0

Clone the repository and enter the project directory.

```bash
git clone https://github.com/HUST-SLOW/DeCo.git
cd DeCo
```

Create and activate the Conda environment.

```bash
conda create --name deco python=3.9
conda activate deco
```

Install the CUDA 12.8 builds of PyTorch and torchvision, then install the remaining dependencies from [requirement.txt](requirement.txt).

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirement.txt
```

Run the shell scripts with **Bash**. The training scripts load [configs/accelerater_config.yaml](configs/accelerater_config.yaml) directly.

<a name="data-and-pretrained-models"></a>

## 👇 Data and pretrained models <a href='#all_catalogue'>[Back to Catalogue]</a>

Run the commands from the repository root. Place each dataset under `data/` or link an existing dataset to the corresponding directory below.

<a name="data-mvtec-ad"></a>

### [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)

MVTec AD provides both the reference products and the targets for within-dataset transfer. For each target, anomalies are transferred from the other 14 products.

```text
data/
└── mvtec_anomaly_detection/
    ├── bottle/
    │   ├── train/good/
    │   ├── test/
    │   │   ├── good/
    │   │   ├── broken_large/
    │   │   ├── broken_small/
    │   │   └── contamination/
    │   └── ground_truth/
    │       ├── broken_large/
    │       ├── broken_small/
    │       └── contamination/
    ├── cable/
    └── ...
```

<a name="data-visa"></a>

### [VisA](https://github.com/amazon-science/spot-diff)

For cross-dataset transfer, DeCo uses **MVTec reference A-LoRAs and VisA target P-LoRAs**. Prepare the normal training images in the following layout. Real target anomalies are reserved for downstream evaluation.

```text
data/
└── visa/
    ├── candle/train/good/
    ├── capsules/train/good/
    ├── cashew/train/good/
    └── ...
```

<a name="product-foreground-masks"></a>

### Product foreground masks

DeCo extracts product foreground masks with the full [U²-Net](https://github.com/xuebinqin/U-2-Net) checkpoint referenced by [DualAnoDiff](https://github.com/yinyjin/DualAnoDiff). Place or link the weights at `model_hub/u2net/u2net.pth`.

For the default cable → bottle experiment, extract foregrounds for the **target** product, bottle. The [conditional mask step](#sh_prepare_masks) uses these foregrounds with the reference anomaly masks.

```bash
bash scripts/extract_foregrounds.sh --products bottle
```

For a fresh run over an entire dataset, use the corresponding extraction command in place of the single-product example:

```bash
bash scripts/extract_foregrounds.sh                # MVTec AD
DATASET=visa bash scripts/extract_foregrounds.sh
```

The extractor reads `<dataset_root>/<product>/train/good/` and writes one PNG per normal training image. Pass `--device cpu` for CPU inference. If any requested product already has an output directory, the extractor stops before processing the batch. Use `--products` to select only the missing products.

```text
data/foreground/
├── mvtec/bottle/000_mask.png
└── visa/candle/000_mask.png
```

For example, `bottle/train/good/000.png` pairs with `data/foreground/mvtec/bottle/000_mask.png`. U²-Net takes a 320 × 320 input. The extractor normalizes its first prediction per image, converts it to 8-bit, resizes to 512 × 512 with bicubic interpolation, and applies Otsu thresholding (product 255, background 0). Each target foreground can be reused across all reference products. If you already have matching masks, place or link them in the same layout and proceed directly to [conditional mask preparation](#sh_prepare_masks). An existing mask named `000.png` also matches the normal image `000.png`.

<a name="stable-diffusion-3-medium"></a>

### [Stable Diffusion 3 Medium](https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers)

Obtain access to the model on its Hugging Face page, then download the complete Diffusers checkpoint using the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/v0.36.0/guides/cli):

```bash
hf auth login
hf download stabilityai/stable-diffusion-3-medium-diffusers --local-dir model_hub/stable-diffusion-3-medium-diffusers
```

```text
model_hub/
└── stable-diffusion-3-medium-diffusers/
    ├── scheduler/
    ├── text_encoder/
    ├── text_encoder_2/
    ├── text_encoder_3/
    ├── tokenizer/
    ├── tokenizer_2/
    ├── tokenizer_3/
    ├── transformer/
    ├── vae/
    └── model_index.json
```

Both training and inference use `model_hub/stable-diffusion-3-medium-diffusers` in [configs/deco.yaml](configs/deco.yaml). You can also link an existing checkpoint to this directory.

<a name="run-deco"></a>

## 💎 Run DeCo <a href='#all_catalogue'>[Back to Catalogue]</a>

Train the P-LoRAs and then the reference A-LoRAs. Before inference, [extract target foregrounds](#product-foreground-masks) and use them to prepare conditional anomaly masks. Inference takes the trained adapters and the prepared image-mask pairs.

Set shared hyperparameters in [configs/deco.yaml](configs/deco.yaml) and select the products, paths, GPU, and training steps in the shell scripts. Each training or inference job uses one GPU. The default target dataset is MVTec AD. For VisA targets, use the VisA sections in the P-LoRA training and inference scripts with MVTec AD references.

<a name="sh_train_product"></a>

### Train P-LoRA

Train a [Product LoRA](models/deco_plora.py) on normal images. The default rank is 64.

```bash
bash scripts/train_product.sh
```

The key arguments are:

- `--dataset`, `--product`: The dataset and product category.
- `--instance_data_dir`: The product's normal training directory, such as `data/mvtec_anomaly_detection/bottle/train/good`.
- `--output_dir`: The directory to save the P-LoRA.
- `--max_train_steps` sets the number of training steps. The supplied scripts use 1,200 steps and all available normal training images for both datasets.
- `--checkpointing_steps`: The checkpoint saving interval.

```text
outputs/checkpoints/<dataset>/<product>/product-checkpoint/
├── pytorch_lora_weights.safetensors
├── run_config.json
├── prompt_map.json
└── checkpoint/
```

<a name="sh_train_anomaly"></a>

### Train A-LoRA

Train an [Anomaly LoRA](models/deco_alora.py) for each MVTec AD reference product. A-LoRA learns a dense update for each selected attention projection while the SD3 backbone and the reference P-LoRA stay frozen.

```bash
bash scripts/train_anomaly.sh
```

The key arguments are:

- `--instance_data_dir`: The reference product's `test/` directory containing anomalous images.
- `--mask_dir`: The reference product's `ground_truth/` directory.
- `--product_lora_path`: The P-LoRA of this **same reference product**.
- `--output_dir`: The directory to save the A-LoRA.
- `--max_train_steps`: `400 × N`, where `N` is the reference product's number of anomaly types.
- `--checkpointing_steps`: The checkpoint saving interval.

The reference product's entry in [mvtec.json](configs/prompts/mvtec.json) supplies the anomaly words. Training uses `training_anomalies` when available and otherwise uses `anomalies`. Inference always uses `anomalies`.

The default objective combines DR-Flow and PI-Flow.

$$
\mathcal{L} = \mathcal{L}_{\mathrm{DR}} + 0.1\,\mathcal{L}_{\mathrm{PI}}.
$$

A-LoRAs are saved to `outputs/checkpoints/mvtec/<reference_product>/anomaly-checkpoint/`. For example, bottle has three anomaly types and is trained for 1,200 steps.

<a name="sh_prepare_masks"></a>

### Prepare conditional masks

After [extracting or supplying target foregrounds](#product-foreground-masks), prepare the target normal-image and anomaly-mask pairs for inference:

```bash
bash scripts/prepare_masks.sh
```

The default example transfers **cable → bottle** and processes each anomaly type in cable's `ground_truth/`. To prepare every product pair for a target dataset, first supply foregrounds for all its target products, then use batch mode:

```bash
bash scripts/prepare_masks.sh --all             # MVTec → MVTec
bash scripts/prepare_masks.sh --all visa        # MVTec → VisA
bash scripts/prepare_masks.sh --all all         # both target datasets
```

Append `--dry_run` to list the planned pairs. Batch mode follows the inference product catalog and reuses completed pairs after checking the manifest settings and referenced files. If you change the input images or foregrounds, pass `--output_root` with a fresh directory.

The single-pair arguments are:

- `--source_dataset`, `--source_product`: The MVTec reference supplying anomaly masks.
- `--target_dataset`, `--target_product`: The product on which anomalies will be generated.
- `--target_data_dir`: The target's normal images.
- `--foreground_dir`: Their corresponding product foreground masks.
- `--source_mask_dir`: The reference product's ground-truth anomaly masks.
- `--output_dir`: The directory for prepared pairs and their manifest.

For each anomaly type, the script visits the reference masks in filename order. It pairs each mask with a different mask chosen at random from the same type, reusing the first mask if it is the only one available.

For each union of two masks, the script checks up to 10 successive target foregrounds by default and saves the first nonempty intersection. The scan restarts for each anomaly type. The manifest lists unsuccessful matches under `rejected`.

Prepared pairs are saved under `outputs/prepared_masks/<target_dataset>/<target_product>/mvtec/<reference_product>/`, with `manifest.json` recording the image-mask correspondence.

<a name="sh_infer"></a>

### Inference

Generate anomalies with the **target P-LoRA** and **reference A-LoRA**:

```bash
bash scripts/infer.sh
```

The key arguments are:

- `--product_lora_path`: The target product's P-LoRA.
- `--anomaly_lora_path`: The reference product's A-LoRA.
- `--ref_data_dir`: The prepared image-mask directory containing `manifest.json`.
- `--output_dir`: The directory to save generated results.
- `--seed_start` sets the first per-image seed for the initial diffusion noise. The VAE samples reference latents from PyTorch's global random number generator.
- `--total_infer_num` sets the image count for **one source-to-target task**. By default, inference uses each prepared pair once in manifest order. A smaller count uses the first pairs, and a larger count cycles through the manifest.

The default configuration uses 25 denoising steps and a guidance scale of 5.0. Inference downsamples each mask to the latent grid for blending and saves the pixel-space mask with the output. A small anomaly region can disappear during downsampling.

For the cable → bottle example, train cable P-LoRA, cable A-LoRA, and bottle P-LoRA, then prepare cable → bottle pairs. For MVTec → VisA, use the VisA target P-LoRA with the MVTec reference A-LoRA.

```text
outputs/images/<target_dataset>/<target_product>/mvtec/<reference_product>/
├── manifest.json
└── <anomaly_type>/
    ├── image/000.png
    ├── mask/000.png
    └── ori_image/000.png
```

To generate editable scripts for all MVTec reference products and VisA targets:

```bash
python utils/generate_infer_sh.py --source_dataset mvtec --target_dataset visa --output_dir scripts/infer_shs
bash scripts/infer_shs/visa/candle/runall.sh
```

The first command writes the scripts and `sampling_plan.json`. The second runs all MVTec AD references for the VisA target `candle`. Prepare the corresponding input pairs and checkpoints before running `runall.sh`.

<a name="downstream-segmentation-tasks"></a>

## 🧐 Downstream segmentation tasks <a href='#all_catalogue'>[Back to Catalogue]</a>

We use DeCo-generated images and masks to train a U-Net for downstream segmentation. The U-Net training and evaluation code is provided by [AnomalyDiffusion](https://github.com/sjtuplayer/anomalydiffusion). You can download the generated image-mask pairs and model checkpoints [here](https://huggingface.co/datasets/HUST-SLOW/DeCo).

For each target product, the exporter pools inference results from `outputs/images/<dataset>/` and samples up to 1,000 triplets without replacement (default seed 42). It numbers them in draw order under `outputs/unet/<dataset>/`. Each triplet contains the generated image, its mask and the original normal image.

```bash
bash scripts/prepare_unet_dataset.sh                     # MVTec AD
bash scripts/prepare_unet_dataset.sh --dataset visa      # MVTec → VisA
```

If you ran only the cable → bottle example, use `bash scripts/prepare_unet_dataset.sh --products bottle --source_products cable` instead.

<a name="results-of-downstream-anomaly-detection"></a>

## 🎖️ Results of downstream anomaly detection <a href='#all_catalogue'>[Back to Catalogue]</a>

Paper-reported U-Net results on MVTec AD and VisA, trained using generated image-mask pairs. I denotes image-level metrics, P denotes pixel-level metrics, and PRO denotes per-region overlap. All values below are percentages; higher is better.

### MVTec AD

| Method | I-AUC | I-AP | I-F1 | P-AUC | P-AP | P-F1 | PRO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CutPaste | 89.8 | 92.1 | 89.8 | 88.2 | 51.9 | 50.7 | 76.4 |
| DRAEM | 94.6 | 97.0 | 94.4 | 92.2 | 54.1 | 53.1 | 83.1 |
| NSA | 93.0 | 95.6 | 91.6 | 92.0 | 52.6 | 52.5 | 82.2 |
| RealNet | 95.2 | 97.0 | 95.3 | 94.0 | 57.7 | 56.6 | 85.2 |
| AnomalyAny | 95.2 | 96.9 | 96.3 | 89.0 | 62.7 | 59.9 | 84.7 |
| AnoStyler | **98.0** | 99.0 | **97.0** | 94.4 | 62.9 | 60.7 | 88.3 |
| UnzipLoRA | 96.6 | 98.5 | 96.6 | 94.6 | 61.9 | 59.2 | 85.0 |
| QR-LoRA | 95.4 | 97.2 | 95.3 | 93.1 | 60.2 | 58.3 | 84.2 |
| **DeCo** | **98.0** | **99.1** | 96.7 | **95.3** | **68.0** | **64.5** | **89.6** |

### VisA: MVTec → VisA

| Method | I-AUC | I-AP | I-F1 | P-AUC | P-AP | P-F1 | PRO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CutPaste | 86.3 | 86.9 | 87.1 | 88.4 | 32.2 | 39.6 | 77.7 |
| DRAEM | 91.8 | 92.9 | 88.6 | 91.4 | 29.5 | 37.2 | 81.9 |
| NSA | 87.3 | 89.8 | 84.2 | 92.6 | 26.1 | 34.2 | 74.2 |
| RealNet | 92.6 | 93.8 | 89.2 | 92.2 | 33.3 | 41.0 | 83.0 |
| AnomalyAny | 88.9 | 86.2 | 85.9 | 90.4 | 31.2 | 33.0 | 84.6 |
| AnoStyler | 93.9 | 95.3 | 90.1 | 93.8 | 31.4 | 36.4 | 84.3 |
| **DeCo** | **95.9** | **97.0** | **92.1** | **96.0** | **41.5** | **46.4** | **88.3** |

<a name="citation"></a>

## Citation <a href='#all_catalogue'>[Back to Catalogue]</a>

If you find DeCo useful in your research, please cite our paper:

```bibtex
@inproceedings{zeng2026deco,
  title={DeCo: Zero-Shot Industrial Anomaly Generation Through Decoupling and Recoupling},
  author={Zeng, Shilei and Li, Xurui and Tang, Yaohan and Zhou, Yu},
  booktitle={European Conference on Computer Vision},
  pages={669--685},
  year={2026},
  organization={Springer}
}
```

<a name="acknowledgements"></a>

## Acknowledgements <a href='#all_catalogue'>[Back to Catalogue]</a>

Our implementation builds on [Hugging Face Diffusers](https://github.com/huggingface/diffusers). The repository organization and experiment-script style follow [SeaS](https://github.com/HUST-SLOW/SeaS). We thank the authors of these projects and the creators of the MVTec AD and VisA datasets for making their work available.

<a name="license"></a>

## License <a href='#all_catalogue'>[Back to Catalogue]</a>

DeCo is released under the **MIT License**, and is fully open for academic research and also allow free commercial usage. To apply for a commercial license, please contact yuzhou@hust.edu.cn.
