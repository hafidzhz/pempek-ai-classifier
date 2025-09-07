# Pempek vs. Submarine Image Classifier 🥟🚢

A simple yet powerful Deep Learning project to demonstrate image classification. This model is trained to distinguish between two visually distinct objects: **Pempek Kapal Selam** (an Indonesian fish cake dish) and a **Submarine** (a watercraft).

This project uses **TensorFlow** with a **Transfer Learning** approach, leveraging the pre-trained **MobileNetV2** model to achieve high accuracy even with a small dataset.



## Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Contributing](#contributing)
- [License](#license)

## Project Overview

The goal of this project is to build a binary image classifier. We chose "Pempek Kapal Selam" and "Submarine" because they represent a fun and clear-cut classification challenge. The model is built using the Keras API within TensorFlow and demonstrates the following key concepts:

-   **Data Augmentation:** To artificially expand the training dataset.
-   **Transfer Learning:** Using a pre-trained model (MobileNetV2) to speed up training and improve performance.
-   **Binary Classification:** A simple, foundational machine learning task.

## Features

-   **High Accuracy:** Achieves high training and validation accuracy thanks to Transfer Learning.
-   **Simple & Understandable Code:** The code is well-commented and structured for easy learning.
-   **Ready to Use:** Includes scripts for both training the model and predicting new images.

## Requirements

The project is built with Python and requires the following libraries. It is highly recommended to use a virtual environment like Conda or venv.

-   Python (3.9 - 3.11 recommended)
-   TensorFlow
-   NumPy
-   Matplotlib (optional, for data visualization)
-   SciPy

## Installation

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/hafidzhz/pempek-ai-classifier.git](https://github.com/hafidzhz/pempek-ai-classifier.git)
    cd pempek-ai-classifier
    ```

2.  **Create and activate a Conda environment:**
    This is the recommended way to manage dependencies.
    ```bash
    # Create an environment named 'tf_env' with Python 3.11
    conda create --name tf_env python=3.11

    # Activate the environment
    conda activate tf_env
    ```

3.  **Install the required packages:**
    ```bash
    conda install tensorflow numpy scipy
    ```
    *or using pip:*
    ```bash
    pip install tensorflow numpy scipy
    ```

## Usage

There are two main scripts: `train.py` to build the model and `predict.py` to use it.

### 1. Preparing the Dataset

Before you can train the model, you need to populate the `dataset` directory.

-   Place all your **pempek kapal selam** images inside `dataset/pempek_kapal_selam/`.
-   Place all your **submarine** images inside `dataset/kapal_selam/`.
-   **Important:** Only use standard image formats like `.jpg`, `.jpeg`, and `.png`. Avoid `.webp` or other unsupported formats.

### 2. Training the Model

Run the `train.py` script from your terminal to start the training process.

```bash
python train.py
```

This script will preprocess the images, train the model using transfer learning, and save the resulting model as pempek_vs_submarine_classifier.h5

### 3. Predicting a New Image
Once the model is trained, you can use predict.py to classify a new image.
``` bash
python predict.py /path/to/your/image.jpg
```