# Reliability Framework for Temporal Explainable AI

This project explores how reliable Explainable AI (XAI) methods are when the input data changes slightly. Instead of only generating explanations, the framework measures how consistent those explanations remain under different perturbations using quantitative stability metrics.

The project uses an LSTM model for stress classification on the WESAD dataset and applies SHAP to explain model predictions.

## Features

- LSTM-based stress classification
- SHAP explanations for model predictions
- Perturbation techniques including Gaussian Noise, Feature Dropout, and Temporal Jitter
- Stability evaluation using Spearman Rank Correlation and Top-K Feature Overlap
- Visualization of explanation consistency and model performance

## Dataset

This project uses the **WESAD (Wearable Stress and Affect Detection)** dataset.

The dataset is not included in this repository due to its size and licensing. Download the dataset from the official WESAD source and place it inside the `data/` folder before running the project.

## Project Structure

```
Explanation_stability_tester/
│── evaluation/
│── explainability/
│── model/
│── perturbation/
│── preprocessing/
│── visualization/
│── results/
│── main.py
│── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/aksharag13/Explanation_stability_tester.git
cd Explanation_stability_tester
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## Running the Project

Run the main script:

```bash
python main.py
```

## Output

The framework generates:

- SHAP explanation plots
- Stability score visualizations
- Temporal heatmaps
- Training history plots
- Summary dashboard
- Stability metrics in CSV and JSON format

## Tech Stack

- Python
- TensorFlow
- SHAP
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Future Improvements

- Support additional XAI methods such as LIME and Integrated Gradients
- Evaluate transformer-based models
- Test on additional physiological datasets

## Author

**Akshara Gattupalli**

B.Tech Computer Science and Engineering (AI & ML)  
Vellore Institute of Technology, Chennai
