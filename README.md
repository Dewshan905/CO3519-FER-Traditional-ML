# Facial Expression Recognition Using Traditional Machine Learning

**Module:** CO3519 – Artificial Intelligence  
**Academic Year:** 2026/2027  
**Implementation Language:** Python 3.11  
**Datasets:** Cohn-Kanade (CK) and JAFFE  
**Approach:** Traditional Machine Learning

## 1. Project Overview

This project implements a Facial Expression Recognition (FER) system using traditional Machine Learning techniques. It classifies facial images into six emotion categories:

- Neutral
- Angry
- Happy
- Surprise
- Sad
- Fear

The system uses the Cohn-Kanade (CK) and Japanese Female Facial Expression (JAFFE) datasets. Handcrafted feature extraction techniques, including Local Binary Patterns (LBP) and Histogram of Oriented Gradients (HOG), are investigated alongside feature fusion.

Four traditional classifiers are evaluated:

- Support Vector Machine (SVM)
- K-Nearest Neighbours (KNN)
- Decision Tree
- Gaussian Naive Bayes

**Deep Learning and neural-network-based methods are not used.** This includes CNNs, RNNs, Transformers and pretrained deep-learning models.

## 2. Project Structure

```text
CO3519_FER_Project/
│
├── datasets/                     # Authorised datasets
│   ├── CK/
│   │   ├── train/
│   │   └── test/
│   └── JAFFE/
│       ├── train/
│       └── test/
│
├── models/                       # Model files
│
├── outputs/                      # Experiment evidence and results
│   ├── reports/
│   └── validated/
│
├── src/
│   ├── data/
│   ├── evaluation/
│   ├── features/
│   ├── models/
│   ├── prediction/
│   └── preprocessing/
│
├── tests/
│   └── test_project.py
│
├── audit_datasets.py
├── main.py
├── run_validated_experiments.py
├── requirements.txt
└── README.md
```

Generated output subdirectories may vary depending on the experiments executed.

## 3. Dataset Setup

The CK and JAFFE datasets were supplied through the lecturer. Original dataset images are not included in this source-code package.

Obtain the datasets through the authorised sources and place them in the following structure:

```text
datasets/
├── CK/
│   ├── train/
│   │   ├── angry/
│   │   ├── fear/
│   │   ├── happy/
│   │   ├── neutral/
│   │   ├── sad/
│   │   └── surprise/
│   └── test/
│       ├── angry/
│       ├── fear/
│       ├── happy/
│       ├── neutral/
│       ├── sad/
│       └── surprise/
│
└── JAFFE/
    ├── train/
    │   ├── angry/
    │   ├── fear/
    │   ├── happy/
    │   ├── neutral/
    │   ├── sad/
    │   └── surprise/
    └── test/
        ├── angry/
        ├── fear/
        ├── happy/
        ├── neutral/
        ├── sad/
        └── surprise/
```

Use the original provided train/test assignments. Do not modify or redistribute the original dataset images.

## 4. Environment Setup

### Requirements

- Windows 10/11
- Python 3.11
- PowerShell
- Git (optional)

### Step 1 – Open the project directory

Open PowerShell in the project root directory.

```powershell
cd "D:\DEGREE\Final Year\CO3519 - Artificial Intelligence\Assigment\CO3519_FER_Project"
```

### Step 2 – Create a virtual environment

```powershell
py -3.11 -m venv .venv
```

### Step 3 – Activate the environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 4 – Upgrade pip

```powershell
python -m pip install --upgrade pip
```

### Step 5 – Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### Step 6 – Verify the environment

```powershell
python --version
```

The expected version is Python 3.11.

Check the core libraries:

```powershell
python -c "import numpy, pandas, cv2, sklearn, skimage, joblib; print('ALL CORE IMPORTS SUCCESSFUL')"
```

## 5. Dataset Audit

Before training, run the dataset audit:

```powershell
python audit_datasets.py
```

The audit checks dataset structure, supported emotion categories, image integrity and available subject information.

Review the generated audit reports under:

```text
outputs/reports/
```

Resolve missing datasets, unsupported folder names or corrupted images before proceeding.

## 6. Run the Experiments

Run the validated experiment pipeline:

```powershell
python run_validated_experiments.py
```

By default, the pipeline evaluates both configured datasets.

### Run CK only

```powershell
$env:FER_DATASET = "CK"
python run_validated_experiments.py
Remove-Item Env:FER_DATASET
```

### Run JAFFE only

```powershell
$env:FER_DATASET = "JAFFE"
python run_validated_experiments.py
Remove-Item Env:FER_DATASET
```

The experiment pipeline evaluates the implemented feature representations and classifier configurations.

Cross-validation and model selection use training data. The independent test partition is used for final evaluation and should not be used to select the best model.

The primary model-selection metric is macro-F1.

## 7. Feature Extraction

The project investigates:

**Local Binary Patterns (LBP):** Represents local facial texture through binary neighbourhood patterns and histograms.

**Spatial LBP:** Preserves regional information by representing texture patterns across different image regions.

**Histogram of Oriented Gradients (HOG):** Represents structural information through local image-gradient orientations.

**Feature Fusion:** Combines LBP and HOG representations to investigate the contribution of texture and gradient information.

## 8. Classification Methods

Four traditional Machine Learning classifiers are evaluated:

1. Support Vector Machine (SVM)
2. K-Nearest Neighbours (KNN)
3. Decision Tree
4. Gaussian Naive Bayes

Hyperparameter configurations are evaluated using cross-validation on the training partition. The selected configuration is subsequently evaluated using the independent test partition.

## 9. Model Evaluation

The project evaluates classification performance using:

- Accuracy
- Balanced Accuracy
- Precision
- Recall
- Macro-F1
- Weighted-F1
- Per-class performance
- Confusion matrices

Experiment results and generated figures are stored in the corresponding output directories.

## 10. Facial Expression Prediction

The prediction interface is provided through `main.py`.

A compatible trained model bundle must be supplied using the `--model` argument.

### Predict an image

```powershell
python main.py "path\to\face_image.jpg" --model "path\to\validated_model.joblib"
```

### Predict an external full image

```powershell
python main.py "path\to\full_image.jpg" --model "path\to\validated_model.joblib" --full-image
```

For the second command, the Haar Cascade face detector is used to locate a facial region before feature extraction and classification.

Replace the example paths with the actual image and model paths available in the project.

Validated models are stored in the corresponding experiment directory:

```text
outputs/validated/<experiment_id>/models/
```

Select the correct model for the dataset being used. Do not assume that an older model in `models/` is the final validated model.

## 11. Automated Testing

Run the test suite:

```powershell
python -m pytest -v
```

For a shorter summary:

```powershell
python -m pytest -q
```

The tests cover important project components, including dataset validation, feature extraction, classifier configurations and prediction error handling.

Record the actual test output when reporting test results. Do not assume tests have passed without executing them.

## 12. Reproducibility

The experiment outputs record relevant information such as:

- Experiment identifier
- Random seed
- Dataset configuration
- Feature representation
- Classifier configuration
- Selected hyperparameters
- Cross-validation results
- Independent test metrics
- Software-version information

Reproduction requires the authorised datasets, compatible dependencies and corresponding experiment configuration.

## 13. Limitations

The CK dataset folder structure does not provide reliable subject identifiers. Therefore, subject-independent cross-validation cannot be established from the available filenames, and image-level stratified cross-validation is used.

JAFFE contains a relatively small number of subjects. Although subject-grouped cross-validation is used, the limited number of groups may affect the stability of validation results.

Haar Cascade detection may also be affected by lighting, pose and occlusion. Handcrafted descriptors may not capture every subtle facial variation.

These limitations should be considered when interpreting the experimental results.

## 14. Dataset Licensing and Protection

The CK and JAFFE datasets were supplied through the lecturer. Original dataset images are treated as protected research assets and are excluded from the distributable source-code package.

Do not redistribute the datasets or upload them to public repositories or external services without the required authorisation.

## 15. Troubleshooting

### Python 3.11 is not found

```powershell
py -3.11 --version
```

### Virtual environment is missing

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### A Python module is missing

Ensure the project environment is activated, then run:

```powershell
python -m pip install -r requirements.txt
```

### Dataset not found

Check that the CK and JAFFE folders exist under `datasets/` and follow the documented folder structure.

Run:

```powershell
python audit_datasets.py
```

### Model file not found

Check the path supplied to `--model`. Use a model file from the appropriate validated experiment directory.

### Face not detected

Check that the image contains a clearly visible face. If the input is already a cropped face, run prediction without `--full-image`.

