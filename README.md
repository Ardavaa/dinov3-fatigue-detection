# Fatigue Detection Using DINOv3

## Overview
This project demonstrates an approach to detect fatigue from images using DINOv3, a state-of-the-art Vision Transformer (ViT) model. The workflow covers data preparation, feature extraction with DINOv3, visualization, and classification using machine learning models.

## Approach

1. **Data Preparation**
   - The dataset is organized into class folders (e.g., `Fatigue`, `NonFatigue`).
   - Images are loaded using PyTorch's `ImageFolder` and split into training and testing sets.
   - Data transformations include resizing, normalization, and conversion to tensors.

2. **Feature Extraction with DINOv3**
   - The DINOv3 model from Hugging Face Transformers is used as a feature extractor.
   - Each image is passed through the model to obtain high-dimensional embedding features.
   - Features are extracted in batches for efficiency, especially when using GPU.

3. **DataFrame Construction**
   - Extracted features, image paths, and labels are stored in Pandas DataFrames for both training and testing sets.
   - The DataFrames are saved as CSV files for further analysis or reuse.

4. **Visualization**
   - Principal Component Analysis (PCA) is applied to reduce the dimensionality of the embeddings.
   - 2D and 3D scatter plots are generated to visualize the separation between classes in the feature space.

5. **Classification**
   - Machine learning classifiers such as K-Nearest Neighbors (KNN) and Logistic Regression are trained on the extracted features.
   - Model performance is evaluated using accuracy, recall, and precision metrics.
   - The best-performing model is used for prediction on new images.

6. **Prediction**
   - The trained model predicts the fatigue status of random test images, displaying the true label, predicted label, and confidence score.

## How to Use
1. Download the dataset and set up the environment as described in the notebook.
2. Run the notebook cells sequentially to:
   - Prepare the data
   - Extract features using DINOv3
   - Visualize embeddings
   - Train and evaluate classifiers
   - Predict on new images

## Requirements
- Python 3.8+
- PyTorch
- torchvision
- transformers
- scikit-learn
- pandas
- matplotlib
- seaborn
- tqdm
- PIL

## Notes
- For best performance, use a GPU-enabled environment.
- The approach can be adapted to other image classification tasks by changing the dataset.

## References
- [DINOv3: Self-supervised Vision Transformers](https://arxiv.org/abs/2304.07193)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/index)
- [PyTorch ImageFolder Documentation](https://pytorch.org/vision/stable/generated/torchvision.datasets.ImageFolder.html)
