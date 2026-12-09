# Generative Prompt Age Estimation

CAP 6415 Computer Vision competition project.

## Task

Predict the age specified in the generative-model prompt used to create each face image. Prompt age may differ from apparent age.

Evaluation metric: root mean squared error (RMSE), measured in years. Lower is better.

Submission format:

```csv
Image,Age
example.jpg,45.5
```

## Submitted results

| Submission | Local validation RMSE | Kaggle public RMSE |
|---|---:|---:|
| Initial fine-tuned age ViT | 5.9312 | 7.10 |
| Final ViT + FaRL SVR ensemble | 5.0037 | **5.82** |

The final submission reduced public RMSE by approximately 18% relative to the initial submission.

Final submission file: `submission_vit_farl_svr_refined.csv`.

Predictions are continuous, without rounding or clipping. The submission contains 96 rows in sample-submission order. Private leaderboard performance is not yet reported here.

The local validation score comes from models fitted on the 339-image fitting subset. After model selection, final predictors were fitted on all 424 labeled images to generate the submitted predictions.

## Data and validation

- 424 labeled images, with prompt ages ranging from 4 to 103.
- 96 unlabeled test images.
- Fixed development split: 339 fitting images and 85 validation images.
- Split seed: 42, stratified by broad age groups.
- No overlapping filenames or byte-identical image files were found between fitting and validation subsets.

During development, validation labels were used for evaluation and model selection, not model fitting. Regression hyperparameters were selected through cross-validation within the fitting subset.

After selecting the final method, the validation images were included in the full-data refit. The reported held-out validation score therefore applies to the development models, not to an independent evaluation of the full-data models.

Obtain competition data through Kaggle and the instructor-provided test-image archive. Images and authentication credentials are not included in this repository.

## Final method

The final prediction is an equally weighted ensemble:

```text
Predicted age = 0.5 × fine-tuned ViT age
              + 0.5 × FaRL-feature SVR age
```

### Age-pretrained Vision Transformer

Starting model:
https://huggingface.co/abhilash88/age-gender-prediction

Source revision:
`197eea7efe525284e55f82d51368c43d18a7f5b2`

The source model contains a ViT backbone and separate age and gender heads. Only the age output is used.

Fine-tuning enabled:

- The last two transformer blocks.
- Final backbone layer normalization.
- The age regression head.

The remaining parameters stayed frozen.

Training configuration:

- AdamW optimizer, weight decay `0.0001`.
- Backbone learning rate: `0.000001`.
- Age-head learning rate: `0.0001`.
- Batch size: 8.
- Loss: mean squared age error divided by 10,000.
- Gradient clipping: maximum norm 1.0.
- Random horizontal flipping during training, probability 0.5.
- Seed: 123.
- Source image processor with explicit 224 × 224 center cropping.
- Evaluation in inference mode with original-image and horizontal-flip predictions averaged.

The seed-123 development run trained for 60 epochs. Its selected checkpoint occurred at epoch 45, with normal-image validation RMSE of 5.9289. Flip averaging produced validation RMSE of 5.9133.

The final full-data ViT was trained from the original pretrained weights on all 424 labeled images for 36 epochs. This approximately matched the number of optimization updates at the selected development checkpoint.

Older checkpoint parameter names were mapped to the installed Transformers naming convention. Strict loading verified weight compatibility. Before fine-tuning, the PyTorch implementation reproduced the original model's approximately 12.67-year validation RMSE.

### FaRL features with support vector regression

Source:
https://github.com/FacePerceiver/FaRL

Pretrained checkpoint:
`FaRL-Base-Patch16-LAIONFace20M-ep64.pth`

FaRL was used as a frozen face-feature extractor with the official CLIP ViT-B/16 loading approach and preprocessing. No FaRL backbone parameters were trained on competition data.

Features from each image and its horizontal flip were averaged. The resulting feature vectors were L2-normalized before regression.

Final SVR configuration:

- Kernel: radial basis function (RBF).
- `C=30.0`.
- `epsilon=0.5`.
- `gamma=1.0`.

Settings were selected using repeated five-fold cross-validation within the 339-image fitting subset, with three repetitions and random state 2026. Target values remained in years.

The selected configuration achieved:

- Repeated fitting-set CV RMSE: 5.4688.
- Held-out FaRL SVR RMSE: 4.9986.
- Held-out 50/50 ViT + FaRL SVR ensemble RMSE: 5.0037.

The final SVR was refitted on all 424 labeled images using the selected settings.

## Experiments

All held-out validation results below use the same 85-image validation subset.

| Experiment | Validation RMSE |
|---|---:|
| Mean fitting-age baseline | 29.13 |
| ImageNet ResNet-18, frozen backbone | 15.02 |
| ResNet layer4 and regression-head fine-tuning | 13.08 |
| Augmented ResNet fine-tuning, 25 epochs | 10.37 |
| Augmented ResNet fine-tuning, 40 epochs | 9.51 |
| Full ResNet fine-tuning | 9.29 |
| Age-pretrained ViT without competition fine-tuning | 12.67 |
| Age-pretrained ViT with linear calibration | 11.93 |
| Augmented ResNet + calibrated age ViT | 8.58 |
| Fully fine-tuned ResNet + calibrated age ViT | 8.60 |
| Frozen EfficientNet-B0 features + Ridge regression | 10.42 |
| Original two-model ensemble blended with EfficientNet | 8.58 |
| Initial fine-tuned age ViT | 5.9312 |
| Seed-123 ViT with flip averaging | 5.9133 |
| FaRL + linear Ridge | 5.8244 |
| ViT + FaRL linear Ridge | 5.3542 |
| Second ViT, seed 456, with flip averaging | 5.9474 |
| Two ViTs + FaRL linear Ridge | 5.3605 |
| FaRL + kernel Ridge | 5.0389 |
| ViT + FaRL kernel Ridge | 5.0144 |
| FaRL + initial SVR settings | 5.0623 |
| ViT + initial FaRL SVR | 4.9749 |
| FaRL + refined SVR settings | 4.9986 |
| **ViT + refined FaRL SVR — submitted method** | **5.0037** |

The initial SVR used `C=100`, `epsilon=1`, and `gamma=1`. The refined configuration was chosen for its better repeated fitting-set CV result: 5.4688 versus 5.5271. The approximately 0.03-year difference between their ensemble validation scores was not treated as decisive evidence.

A further experiment unfreezing four ViT blocks did not improve the existing checkpoint and was not included in the final submission.

### Stability checks

Fixed FaRL regression configurations were also compared across three additional five-fold fitting-set splits:

| Method | Mean OOF RMSE across splits |
|---|---:|
| Linear Ridge | 6.5151 |
| Kernel Ridge | 5.5090 |
| Initial SVR | 5.5104 |

Both nonlinear methods outperformed linear Ridge on every additional split. These were stability checks using data already involved in parameter selection, not independent test evaluations.

Feature normalization and scaling were performed within the appropriate cross-validation pipelines.

## Running the notebook in Google Colab

Notebook: `Mahgoub_CAP6415_Comp_GPAE.ipynb`

1. Open the notebook in Google Colab with a GPU runtime.
2. Install the required packages.
3. Authenticate through the KaggleHub login prompt.
4. Download the Kaggle competition files.
5. Place the instructor-provided test ZIP in Google Drive and update its path.
6. Mount Drive and configure the output paths.
7. Follow the data-loading, model-definition, experiment, and export cells.

The notebook preserves the exploratory sequence, including approaches that did not improve performance. Some cells resume experiments or depend on earlier runtime variables. It is an experiment notebook rather than a verified one-click execution pipeline.

Use separate experiment names and output directories to avoid overwriting checkpoints. A complete fresh-environment execution has not been verified.

## Reproducing the final submission

Required artifacts:

- Full-data ViT checkpoint:
  `age_vit_full424_flip_seed123_final.pt`
- Full-data FaRL SVR pipeline:
  `results/farl_svr_refined_full424.joblib`
- Official FaRL pretrained checkpoint:
  `FaRL-Base-Patch16-LAIONFace20M-ep64.pth`
- Competition test images and sample-submission ordering.

**Final ViT checkpoint download: (https://drive.google.com/file/d/1MqrS5lCKZ_uHz_k76tG-7kUbLbI0mwMR/view?usp=sharing)**

Use the notebook's corrected `TrainableAgeViT` definition, the recorded source configuration, and matching image processor. Load the full-data ViT checkpoint with strict weight matching.

For each test image:

1. Predict age with the ViT for the original and horizontally flipped image, then average those predictions.
2. Extract FaRL features using its preprocessing for the original and horizontally flipped image, then average the feature vectors.
3. Pass the averaged FaRL features through the saved SVR pipeline, which includes L2 normalization.
4. Average the ViT and SVR age predictions with equal weights.
5. Export exactly the columns `Image,Age` in sample-submission order.

Do not round or clip predictions.

The export code checks image coverage, unique filenames, 96 rows, sample ordering, correct columns, and finite predictions.

`results/final_test_components.csv` records the two component predictions and the final ensemble. Averaging its component columns also allows the submitted CSV to be reconstructed without running neural inference.

Use the recorded package versions when loading serialized scikit-learn pipelines.

## Repository artifacts

The repository includes the experiment notebook, dependency information, fitting and validation splits, and saved experiment outputs.

Final artifacts under `results/` include:

- `submission_vit_farl_svr_refined.csv`
- `farl_svr_refined_full424.joblib`
- `final_test_components.csv`
- `final_method.json`
- `svr_refined_validation.csv`
- `svr_refined_cv_search.csv`
- `robustness_cv_results.csv`
- `robustness_oof_predictions.csv`

Large neural-network checkpoints are stored externally rather than committed to GitHub.

## Initial checkpoint recovery

The first accepted submission, `submission_age_vit_fallback.csv`, scored 7.10 public RMSE. Its recorded selected checkpoint was epoch 41, with validation RMSE of 5.9312.

During a later recovery session, the available checkpoint contained epoch-13 weights. The cause was not established, and that recovered checkpoint cannot reproduce the initial submission.

The initial CSV and recorded outputs were preserved. Subsequent experiments used separate filenames and checkpoint-save verification. The final ensemble uses the separate full-data ViT checkpoint listed above.

## Limitations

- Only 85 images were available for held-out validation.
- Repeated model selection on that split can make validation performance optimistic.
- FaRL regression methods received fitting-set cross-validation checks, but the complete ViT ensemble was not evaluated through nested cross-validation.
- The full-data predictors were fitted after method selection and have no separate local held-out score.
- Local ensemble validation RMSE was 5.0037; public leaderboard RMSE was 5.82.

## Attribution

- ResNet-18 and EfficientNet-B0 with ImageNet weights: Torchvision.
- Original age-pretrained ViT:
  https://huggingface.co/abhilash88/age-gender-prediction
- ONNX conversion used for initial evaluation:
  https://huggingface.co/onnx-community/age-gender-prediction-ONNX
- FaRL face representation model:
  https://github.com/FacePerceiver/FaRL
- CLIP implementation:
  https://github.com/openai/CLIP
- Regression models and cross-validation utilities: scikit-learn.

The age-model repositories list an Apache-2.0 license, and the original age model reports training on UTKFace. FaRL and CLIP repositories provide MIT license information; consult their source repositories for applicable terms.

ONNX source revision:
`6c138f6454d37dd55e5d4648e23e1ec23844e705`

This project adapts pretrained models and does not claim to have trained their original representations from scratch.

## AI assistance disclosure

OpenAI ChatGPT assisted with code planning, review,
debugging, and documentation drafts.
I executed the experiments in Google Colab and submitted the predictions.

## Competition

https://www.kaggle.com/competitions/cap6415-competition-generative-prompt-age-estimation
