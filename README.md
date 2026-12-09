# Generative Prompt Age Estimation

CAP 6415 Computer Vision competition project.

## Task

Predict the age specified in the generative-model prompt used to create
each face image. Prompt age may differ from apparent age.

Evaluation metric: root mean squared error (RMSE), measured in years.
Lower is better.

Submission format:

```csv
Image,Age
example.jpg,45.5
```

## Submitted results

| Evaluation | RMSE (years) |
|---|---:|
| Local validation | 5.9312 |
| Kaggle public leaderboard | 7.10 |

The submitted model is an age-pretrained Vision Transformer fine-tuned
on competition prompt-age labels. Epoch 41 was selected using local
validation RMSE during a 60-epoch experiment.

The submission contains 96 continuous predictions without rounding or
clipping. The public leaderboard score was obtained after model selection.

## Data and validation

- 424 labeled images, with ages ranging from 4 to 103.
- 96 unlabeled test images.
- Fixed split: 339 fitting images and 85 validation images.
- Split seed: 42, stratified by broad age groups.
- No overlapping filenames or byte-identical files were found between
  the fitting and validation portions.

Validation labels were used for evaluation and model selection, not
gradient updates. Calibration and regression models were fitted only
on fitting-set data.

Obtain competition data through Kaggle and the instructor-provided
test-image archive. Images and authentication credentials are not
included in this repository.

## Experiments

All validation results use the same held-out split.

| Experiment | Validation RMSE (years) |
|---|---:|
| Mean fitting-age baseline | 29.13 |
| ImageNet ResNet-18, frozen backbone | 15.02 |
| ResNet layer4 and regression-head fine-tuning | 13.08 |
| Augmented ResNet fine-tuning, 25 epochs | 10.37 |
| Augmented ResNet fine-tuning, 40 epochs | 9.51 |
| Full ResNet fine-tuning | 9.29 |
| Age-pretrained ViT without competition fine-tuning | 12.67 |
| Age-pretrained ViT with linear calibration | 11.93 |
| Augmented ResNet + calibrated age ViT ensemble | 8.58 |
| Fully fine-tuned ResNet + calibrated age ViT ensemble | 8.60 |
| Frozen EfficientNet-B0 features + Ridge regression | 10.42 |
| Original two-model ensemble blended with EfficientNet | 8.58 |
| Age-pretrained ViT fine-tuned on prompt ages | **5.93** |

EfficientNet Ridge regularization was selected using five-fold
cross-validation within the fitting set. Feature scaling was fitted
separately within each fold.

The final submitted model is the fine-tuned age ViT alone.

## First Submission

Starting model:
https://huggingface.co/abhilash88/age-gender-prediction

Source revision used:
`197eea7efe525284e55f82d51368c43d18a7f5b2`

The model has a ViT backbone and separate age and gender heads.
Only the age prediction is used.

Fine-tuning enabled:
- The last two transformer blocks.
- Final backbone layer normalization.
- The age regression head.

The remaining parameters stayed frozen.

Training configuration:
- AdamW optimizer; weight decay 0.0001.
- Backbone learning rate: 0.000001.
- Age-head learning rate: 0.0001.
- Batch size: 8.
- Loss: mean squared age error divided by 10,000.
- Gradient clipping: maximum norm 1.0.
- Training extended in stages to 20, 40, and 60 epochs.
- Best checkpoint: epoch 41.
- Dropout enabled in trained blocks and the age head during training;
  disabled for evaluation.

Preprocessing used the source ViTImageProcessor with an explicit
224 × 224 center-crop size. This final ViT experiment did not use
random image augmentation.

Older checkpoint parameter names were mapped to the installed
Transformers naming convention. Strict loading checked all weights.
Before fine-tuning, the PyTorch implementation reproduced the ONNX
model's 12.67-year validation RMSE.

## Running the notebook in Google Colab

Notebook: `Mahgoub_CAP6415_Comp_GPAE.ipynb`

1. Open the notebook in Google Colab with a GPU runtime.
2. Install the required packages.
3. Authenticate through the KaggleHub login prompt.
4. Download the Kaggle competition files.
5. Place the provided test ZIP in Google Drive and adjust
   the notebook path as necessary.
6. Mount Drive and configure `OUTPUT_DIR`.

The notebook records exploratory experiments and final-model training.
Some training cells resume from saved checkpoints. A fresh experiment
should use a separate output directory.

A complete fresh-environment execution has not been verified.

## Saved predictions and checkpoint recovery

The accepted submission is `submission_age_vit_fallback.csv`,
which achieved 7.10 public leaderboard RMSE. Its original selected
checkpoint was epoch 41, with validation RMSE of 5.9312.

During a later recovery session, the available checkpoint and its
downloaded copy contained epoch-13 weights instead. The cause has
not been established. Consequently, that checkpoint does not
reproduce the accepted submission.

The submitted CSV and recorded notebook outputs were preserved.
A separate fine-tuning experiment is underway, with checkpoint
save verification. Its results and checkpoint access will be
documented after evaluation.

## Limitations

Only 85 images were available for held-out validation. Repeated model
and checkpoint selection can make this score optimistic. The final
ViT was not evaluated through cross-validation.

The submitted model used 339 fitting images; validation images were
not added to its training set.

Local validation RMSE was 5.9312, while public leaderboard RMSE was
7.10. Performance therefore differed between the two evaluation sets.

## Attribution

- ResNet-18 and EfficientNet-B0 with ImageNet weights: Torchvision.
- Original age-pretrained ViT:
  https://huggingface.co/abhilash88/age-gender-prediction
- ONNX conversion used for initial evaluation:
  https://huggingface.co/onnx-community/age-gender-prediction-ONNX

The age-model repositories list an Apache-2.0 license. The original
model reports training on UTKFace.

ONNX source revision used:
`6c138f6454d37dd55e5d4648e23e1ec23844e705`

This project adapts pretrained models and does not claim to have
trained their original representations from scratch.

## AI assistance disclosure

OpenAI ChatGPT assisted with experiment planning, review,
debugging, and documentation drafts.
I executed the experiments in Google Colab and submitted the predictions.

## Competition

https://www.kaggle.com/competitions/cap6415-competition-generative-prompt-age-estimation
