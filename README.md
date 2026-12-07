# Generative Prompt Age Estimation

CAP 6415 Computer Vision competition project.

## Task

Predict the age specified in the generative-model prompt used to create
each face image. The target is prompt age, which may differ from apparent age.

Evaluation metric: root mean squared error (RMSE), reported in years.
Lower is better.

Submission format:

```csv
Image,Age
example.jpg,45.5
```

## Data and validation

- 424 labeled training images.
- 96 unlabeled test images.
- Training ages range from 4 to 103.
- Fixed split: 339 fitting images and 85 validation images.
- Split seed: 42, stratified by broad age groups.
- No overlapping filenames or byte-identical image files were found
  between the fitting and validation portions.

Competition data is obtained through Kaggle and the instructor-provided
test-image archive. Data and authentication credentials are not included
in this repository.

## Experiments completed

All results below use the same held-out validation split.

| Experiment | Best validation RMSE (years) |
|---|---:|
| Constant prediction: mean fitting-set age | 29.13 |
| ImageNet-pretrained ResNet-18, frozen backbone | 15.02 |
| Fine-tune ResNet-18 layer4 and regression head | 13.08 |
| Fine-tuning with training augmentation, 25 epochs | 10.37 |
| Continue augmented fine-tuning to 40 epochs | 9.51 |

The regression head was first trained for 30 epochs.
Each initial fine-tuning experiment started from that saved head-training
checkpoint. The augmented experiment was then continued from 25 to
40 fine-tuning epochs; its best checkpoint occurred at epoch 38.

These are local validation results, not Kaggle leaderboard scores.

## Method

The ResNet-18 classifier was replaced with a single-output regression head.
Age targets were divided by 100 during training, and predictions were
converted back to years for evaluation.

- Loss: mean squared error.
- Batch size: 32.
- Frozen-head optimizer: Adam, learning rate 0.001.
- Fine-tuning optimizer: AdamW, weight decay 0.0001.
- Fine-tuning learning rates: 0.00001 for layer4 and 0.0001 for the head.
- BatchNorm running statistics remained fixed during fine-tuning.
- Validation preprocessing remained deterministic.
- Training augmentation used random cropping and horizontal flipping.

The notebook contains the exact preprocessing and training code.

## Running the current notebook

1. Obtain access to the Kaggle competition using the required FAU account.
2. Open the notebook in Google Colab and select a GPU runtime.
3. Install its required packages.
4. Authenticate with KaggleHub through its login prompt.
   Do not put API tokens in notebook source or Git.
5. Download competition files using the notebook's KaggleHub cell.
6. Upload the instructor-provided test ZIP to Google Drive and adjust
   the notebook path if necessary.
7. Mount Drive and run cells in order.

The notebook currently uses Google Drive to save checkpoints and results.
Adjust `OUTPUT_DIR` for another environment.

Full-notebook execution retrains the experiments. Instructions for
inference from the final selected checkpoint will be added when the
submission model is finalized.

## Current status

Completed:
- Data loading and test-image coverage checks.
- Fixed validation split and constant baseline.
- ResNet-18 experiments and validation error analysis.
- Checkpoint and experiment-output saving.

Pending:
- Evaluate an additional age-pretrained model.
- Finalize the prediction approach.
- Generate and verify the submission CSV.
- Submit to Kaggle and record the score.
- Finalize dependency versions and checkpoint retrieval instructions.

## Limitations

The dataset is small, and repeated model selection on one validation split
can make the reported validation score optimistic. No cross-validation
has been completed. Performance on synthetic prompt ages may differ from
performance on real faces or biological age estimation.

## Attribution

The ResNet-18 architecture and ImageNet-pretrained
`ResNet18_Weights.IMAGENET1K_V1` weights are provided by Torchvision.

Additional pretrained models, if used, will be documented with their
source, revision, license, and preprocessing requirements.

## AI assistance disclosure

OpenAI ChatGPT assisted with planning, code generation, debugging,
interpretation of results, and documentation drafts. The notebook was
executed by the student in Google Colab. AI assistance will be disclosed
as required by the competition rules.

## Competition

https://www.kaggle.com/competitions/cap6415-competition-generative-prompt-age-estimation
