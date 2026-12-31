# Facial Expression Recognition Using Traditional Machine Learning

**Module:** CO3519 – Artificial Intelligence  
**Academic Year:** 2026/2027  
**Programme:** BSc (Hons) Software Engineering  
**Implementation Language:** Python 3.11  
**Primary Frameworks:** OpenCV, Scikit-learn, Scikit-image  
**Datasets:** Cohn-Kanade (CK) and Japanese Female Facial Expression (JAFFE)  
**Approach:** Traditional Machine Learning

---

## 1. Project Overview

This project develops a Facial Expression Recognition (FER) system using traditional Machine Learning techniques. The system analyses facial images and classifies them into six basic facial expression categories:

1. Neutral
2. Angry
3. Happy
4. Surprise
5. Sad
6. Fear

The implementation investigates two facial expression datasets: the Cohn-Kanade (CK) dataset and the Japanese Female Facial Expression (JAFFE) dataset.

Handcrafted feature extraction methods are used to represent facial texture and structural information. These include:

- Local Binary Patterns (LBP)
- Spatial Local Binary Patterns (Spatial LBP)
- Histogram of Oriented Gradients (HOG)
- Feature Fusion

Four traditional Machine Learning classifiers are evaluated:

- Support Vector Machine (SVM)
- K-Nearest Neighbours (KNN)
- Decision Tree
- Gaussian Naive Bayes

The project does not use Deep Learning or neural-network-based approaches. CNNs, RNNs, Transformers and pretrained deep-learning models are outside the scope of this implementation.

## 2. Project Objectives

The main objectives are to:

- Investigate relevant facial expression recognition research and datasets.
- Prepare and validate the selected facial image datasets.
- Apply image preprocessing techniques using OpenCV.
- Investigate handcrafted feature extraction techniques.
- Train and evaluate multiple traditional Machine Learning classifiers.
- Compare feature representations and classifier performance.
- Evaluate performance independently on the test partitions.
- Investigate the strengths and limitations of the implemented approaches.
- Provide a reproducible implementation with installation and execution instructions.

## 3. Repository Structure

The project is organised into the following main directories and files:

```text
CO3519_FER_Project/
│
├── .github/
├── .vscode/
│
├── datasets/
│   ├── CK/
│   │   ├── train/
│   │   └── test/
│   │
│   └── JAFFE/
│       ├── train/
│       └── test/
│
├── models/
│
├── outputs/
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

**Directory descriptions:**

| Directory / File | Purpose |
|---|---|
| `datasets/` | CK and JAFFE dataset organisation |
| `models/` | Model storage |
| `outputs/` | Experiment results, reports and figures |
| `src/data/` | Dataset loading and validation |
| `src/preprocessing/` | Image preprocessing and face detection |
| `src/features/` | Feature extraction methods |
| `src/models/` | Classifier configurations and training |
| `src/evaluation/` | Model evaluation |
| `src/prediction/` | Facial expression prediction |
| `tests/` | Automated tests |
| `audit_datasets.py` | Dataset validation utility |
| `main.py` | Prediction entry point |
| `run_validated_experiments.py` | Experiment execution |
| `requirements.txt` | Python dependencies |

Generated experiment subdirectories may vary depending on the executed experiment configurations.

## 4. Dataset Information and Organisation

### 4.1 Selected Datasets

This project uses two facial expression datasets supplied through the lecturer for academic development and experimentation.

**Cohn-Kanade (CK)**

The CK dataset is used to investigate facial expression recognition using labelled facial images. The project organises the available images into training and testing partitions.

**Japanese Female Facial Expression (JAFFE)**

The JAFFE dataset is used as a second dataset to investigate model performance on a different facial image collection. Subject information is considered when performing subject-grouped validation.

### 4.2 Dataset Inventory

The current repository inventory records:

| Dataset | Image files |
|---|---:|
| CK | 484 |
| JAFFE | 183 |
| **Total** | **667** |

These counts describe the current project inventory and should not be interpreted as the total original size of either research dataset.

### 4.3 Dataset Folder Structure

The expected folder organisation follows the actual dataset folder naming used by the project.

```text
datasets/
│
├── CK/
│   ├── train/
│   │   ├── anger/
│   │   ├── fear/
│   │   ├── happy/
│   │   ├── neutral/
│   │   ├── sadness/
│   │   └── surprise/
│   │
│   └── test/
│       ├── anger/
│       ├── fear/
│       ├── happy/
│       ├── neutral/
│       ├── sadness/
│       └── surprise/
│
└── JAFFE/
    ├── train/
    │   ├── Angry/
    │   ├── Fear/
    │   ├── Happy/
    │   ├── Neutral/
    │   ├── Sad/
    │   └── Surprise/
    │
    └── test/
        ├── Angry/
        ├── Fear/
        ├── Happy/
        ├── Neutral/
        ├── Sad/
        └── Surprise/
```

**Important:** Preserve the original folder names and the provided train/test assignments. Do not rename, mix or redistribute the original dataset images without the required authorisation.

### 4.4 Dataset Usage and Licensing

The CK and JAFFE images used in this academic project were supplied through the lecturer and are included in the current project repository.

The original ownership and applicable usage conditions remain with the respective dataset providers.

The presence of dataset files in this repository does not grant unrestricted redistribution or commercial reuse rights. Anyone wishing to reuse or redistribute the images must consult the original dataset documentation and obtain any required permissions.

## 5. System Requirements

The project is developed and intended to run in the following environment:

| Requirement | Version / Tool |
|---|---|
| Operating System | Windows 10 / Windows 11 |
| Programming Language | Python 3.11 |
| IDE | Visual Studio Code |
| Terminal | Windows PowerShell |
| Version Control | Git |
| Machine Learning | Scikit-learn |
| Image Processing | OpenCV |
| Feature Extraction | Scikit-image |
| Model Persistence | Joblib |

A Python 3.11 installation and access to the project dataset directories are required.

## 6. Installation and Setup

Follow these steps to set up the project on a Windows computer.

### Step 1 – Clone the Repository

Open PowerShell and navigate to the directory where the project should be stored.

```powershell
git clone https://github.com/Dewshan905/CO3519-FER-Traditional-ML.git
```

Navigate into the downloaded repository:

```powershell
cd CO3519-FER-Traditional-ML
```

Alternatively, download the repository ZIP from GitHub and extract it.

### Step 2 – Check Python Installation

Verify that Python 3.11 is installed:

```powershell
py -3.11 --version
```

The expected major and minor version is Python 3.11.

If Python 3.11 is not installed, install it before continuing.

### Step 3 – Create a Virtual Environment

Create an isolated Python environment:

```powershell
py -3.11 -m venv .venv
```

### Step 4 – Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, temporarily allow script execution in the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 5 – Upgrade pip

```powershell
python -m pip install --upgrade pip
```

### Step 6 – Install Project Dependencies

Install the required Python packages:

```powershell
python -m pip install -r requirements.txt
```

Allow the installation to complete before proceeding.

### Step 7 – Verify the Installation

Check the Python version:

```powershell
python --version
```

Check the main project dependencies:

```powershell
python -c "import numpy, pandas, cv2, sklearn, skimage, joblib; print('ALL CORE IMPORTS SUCCESSFUL')"
```

If the imports succeed, the main project libraries are available in the active environment.

## 7. Dataset Validation

Before running experiments, validate the dataset structure and image files.

Run:

```powershell
python audit_datasets.py
```

The dataset audit is designed to inspect:

- Dataset directory organisation.
- Supported emotion categories.
- Image file availability and integrity.
- Available subject information.
- Dataset-related validation issues.

Review the generated audit information under:

```text
outputs/reports/
```

If the audit identifies missing folders, unsupported labels or corrupted images, resolve those issues before executing the experiments.

## 8. Image Preprocessing and Face Detection

The project uses OpenCV-based image processing.

The preprocessing workflow includes image loading, grayscale processing, histogram equalisation and image resizing according to the implemented configuration.

The project also implements Haar Cascade face detection for external full-image prediction.

Face detection is used to locate a facial region before feature extraction when the input is a full image.

Already cropped facial images can be processed without applying full-image face detection.

## 9. Feature Extraction

The project investigates handcrafted feature extraction methods.

### 9.1 Local Binary Patterns (LBP)

LBP represents local texture information by comparing neighbouring pixel intensities with a central pixel and encoding the comparisons into binary patterns.

The resulting patterns are represented using histograms.

### 9.2 Spatial LBP

Spatial LBP extends the basic LBP representation by extracting texture information from separate image regions.

This helps preserve some spatial information about different facial areas.

### 9.3 Histogram of Oriented Gradients (HOG)

HOG represents local image structure through gradient magnitude and orientation information.

It is investigated to capture facial edge and shape-related characteristics.

### 9.4 Feature Fusion

Feature Fusion combines the LBP and HOG feature representations.

The objective is to investigate whether combining texture information and gradient-based structural information improves classification performance.

## 10. Machine Learning Classifiers

Four traditional classifiers are evaluated.

| Classifier | Purpose |
|---|---|
| Support Vector Machine | Investigates classification using separating decision boundaries |
| K-Nearest Neighbours | Classifies samples using neighbouring training observations |
| Decision Tree | Investigates rule-based classification |
| Gaussian Naive Bayes | Applies probabilistic classification under conditional independence assumptions |

The models are evaluated using the feature representations implemented in the project.

Model selection is based on training-data cross-validation, with macro-F1 as the primary selection metric.

## 11. Running the Experiments

### 11.1 Run the Complete Experiment Pipeline

Activate the project virtual environment and execute:

```powershell
python run_validated_experiments.py
```

The script is configured to evaluate the available datasets and experiment configurations.

### 11.2 Run CK Experiments Only

```powershell
$env:FER_DATASET = "CK"

python run_validated_experiments.py

Remove-Item Env:FER_DATASET
```

### 11.3 Run JAFFE Experiments Only

```powershell
$env:FER_DATASET = "JAFFE"

python run_validated_experiments.py

Remove-Item Env:FER_DATASET
```

### 11.4 Experiment Outputs

Experiment results are stored under:

```text
outputs/
```

Validated experiment runs are organised under:

```text
outputs/validated/
```

Each experiment may contain model files, configuration information, metrics, evaluation reports and generated figures.

The exact output structure depends on the experiment configuration.

**Experimental integrity:** Training-data cross-validation is used for model selection. The independent test partition is reserved for final evaluation and must not be used to choose the best model.

## 12. Model Evaluation

The project evaluates model performance using several classification metrics:

- Accuracy
- Balanced Accuracy
- Precision
- Recall
- Macro-F1
- Weighted-F1
- Per-class performance
- Confusion matrices

Macro-F1 is particularly useful for examining performance across emotion categories because it gives equal importance to each class.

Confusion matrices help identify which emotions are frequently misclassified.

Results should be interpreted with consideration of dataset size, class distribution and the limitations of the selected datasets.

## 13. Facial Expression Prediction

The project provides a command-line prediction interface through:

```text
main.py
```

A compatible trained model must be supplied through the `--model` argument.

### 13.1 Predict an Already Cropped Face Image

```powershell
python main.py "path\to\face_image.jpg" --model "path\to\model.joblib"
```

### 13.2 Predict an External Full Image

```powershell
python main.py "path\to\full_image.jpg" --model "path\to\model.joblib" --full-image
```

The `--full-image` option uses the implemented Haar Cascade face detection process to locate the facial region before classification.

Replace the example image and model paths with the actual paths available in your project.

### 13.3 Selecting a Model

Validated models are stored in the relevant experiment directories:

```text
outputs/validated/<experiment_id>/models/
```

Use a model that matches the intended dataset and its feature configuration.

Do not assume that an older model stored directly in `models/` is the best validated model.

## 14. Automated Testing

The project includes automated tests under:

```text
tests/
```

To execute the test suite, run:

```powershell
python -m pytest -v
```

For a shorter test summary:

```powershell
python -m pytest -q
```

The test suite covers important project components, including dataset validation, feature extraction, classifier configurations and prediction error handling.

Test results must be reported based on actual execution output. No test success should be assumed without running the test suite.

## 15. Reproducibility

The project is organised to support repeatable experimentation.

Reproduction requires:

1. A compatible Python 3.11 environment.
2. Installation of the required dependencies.
3. Correctly organised authorised datasets.
4. The appropriate experiment configuration.
5. Execution of the experiment pipeline.
6. Examination of the generated evaluation evidence.

Experiment records may contain details such as:

- Experiment identifiers.
- Random seeds.
- Dataset configuration.
- Feature representation.
- Classifier configuration.
- Selected hyperparameters.
- Cross-validation results.
- Independent test metrics.
- Software-version information.

The saved experiment outputs should be used when comparing historical runs. Results from different experiment configurations must not be mixed without explanation.

## 16. Limitations

The project has several limitations that should be considered when interpreting its results.

**CK subject information:** The available CK folder structure does not provide reliable subject identifiers through the image filenames. Therefore, subject-independent cross-validation cannot be established from the available filenames, and image-level stratified cross-validation is used.

**JAFFE dataset size:** JAFFE contains a relatively small number of subjects. Subject-grouped validation helps reduce subject leakage, but the limited number of groups can affect validation stability.

**Handcrafted features:** LBP and HOG represent selected texture and gradient characteristics. They may not capture every subtle facial variation.

**Face detection:** Haar Cascade performance can be affected by lighting, pose, occlusion and image quality.

**Dataset generalisation:** Performance on these datasets does not automatically establish equivalent performance on unrestricted real-world facial images.

These limitations should be considered when evaluating the system and proposing future improvements.

## 17. Ethical Considerations and Dataset Protection

Facial images are sensitive personal data and should be handled responsibly.

The datasets used in this project are subject to their original ownership and usage conditions.

The inclusion of images in an academic project does not grant unrestricted permission to redistribute them, publish them elsewhere or use them commercially.

Researchers and developers should:

- Respect dataset licensing and usage conditions.
- Avoid unauthorised redistribution.
- Protect original dataset files.
- Avoid making unsupported claims about people's emotional states.
- Recognise the limitations and potential biases of facial expression classification.

## 18. Troubleshooting

### Python 3.11 Is Not Found

Check the installed Python versions:

```powershell
py --list
```

Then verify Python 3.11:

```powershell
py -3.11 --version
```

### Virtual Environment Is Not Activated

Activate it using:

```powershell
.\.venv\Scripts\Activate.ps1
```

### A Python Module Is Missing

Confirm that the virtual environment is active, then reinstall the project dependencies:

```powershell
python -m pip install -r requirements.txt
```

### Dataset Not Found

Check that the dataset directories are available under:

```text
datasets/
```

Then execute:

```powershell
python audit_datasets.py
```

### Model File Not Found

Check the path supplied to the `--model` argument.

Use the appropriate model file from the relevant validated experiment directory.

### Face Not Detected

Check that the input image contains a clearly visible face.

If the input is already a cropped facial image, run prediction without the `--full-image` option.

---

## 19. Academic Project Information

**Project Title:** Facial Expression Recognition Using Traditional Machine Learning

**Module:** CO3519 – Artificial Intelligence

**Academic Year:** 2026/2027

**Programme:** BSc (Hons) Software Engineering

**Implementation Language:** Python 3.11

**Repository:**  
https://github.com/Dewshan905/CO3519-FER-Traditional-ML

This repository contains the implementation, project documentation, experiment resources and supporting files for the CO3519 Artificial Intelligence Assessment 1 project.

**Note:** Experimental claims, model performance and test results should be supported by the corresponding saved evidence and actual execution outputs.