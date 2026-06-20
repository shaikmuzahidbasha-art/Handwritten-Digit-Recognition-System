# Handwritten Digit Recognition Using CNN

## Overview

This project implements a Handwritten Digit Recognition System using Convolutional Neural Networks (CNN) with TensorFlow and Keras.

The model is trained on digit image datasets and can recognize custom handwritten digit images after preprocessing and classification.

## Features

* Handwritten digit recognition (0–9)
* CNN-based deep learning model
* Image preprocessing using OpenCV
* Custom digit image testing
* TensorFlow and Keras implementation
* Visualization using Matplotlib

## Project Structure

```text
Handwritten-Digit-Recognition-Using-CNN/
│
├── code/
│   └── digit_recognition.py
│
├── Datasets/
│   └── myDigits/
│       ├── img1.jpeg
│       ├── img2.jpeg
│       └── ...
│
├── output/
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Dataset

Due to GitHub file size limitations, the training and testing datasets used for model development are not included in this repository.

The repository only contains:

* Sample handwritten digit images in the `myDigits` folder
* Source code for training and prediction
* Trained model file (`digit_model.h5`) if provided

To retrain the model, users must download or prepare their own handwritten digit datasets and update the dataset paths in the code.

## Custom Testing

Place your handwritten digit images inside:

```text
Datasets/myDigits/
```

Supported formats:

* .png
* .jpg
* .jpeg
* .bmp

Run the script and the model will predict the digit present in each image.

## Results

The model successfully recognizes handwritten digits and displays predictions using Matplotlib visualization.

Example predictions:

| Image     | Predicted Digit |
| --------- | --------------- |
| img1.jpeg | 2               |
| img2.jpeg | 5               |
| img3.jpeg | 5               |
| img4.jpeg | 5               |

(Results may vary depending on handwriting style and image quality.)

## Future Improvements

* Improve model accuracy
* Add GUI interface
* Deploy as web application
* Real-time digit recognition from webcam

## Author

**Shaik Muzahid Basha**
