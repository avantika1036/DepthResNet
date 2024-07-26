# DepthResNet

# Project Overview
<p>This project provides a REST API for machine learning models including KNN, ResNet, PCA with Random Forest. Additionally, a command-line interface (CLI) is available as a pip package for local usage.</p>

# Models
<p>KNN: [Brief description of KNN model and its usage]</p>
<p>ResNet: [Brief description of ResNet model and its usage]</p>
<p>PCA with Random Forest: [Brief description of the combined model]</p>

## Version Dependencies
<p>TensorFlow 2.15.0</p>
<p>Keras 2.15.0</p>
<p>Scikit-Learn 1.2.2</p>
<p>Pillow</p>
<p>Flask 3.0.3</p>
<p>Matplotlib</p>
<p>NumPy</p>

## Contributing
<p>Aarya Gawade</p>
<p>Avantika Pandey</p>
<p>Koyel Kalita</p>
<p>Vaishnavi K </p>

## CLI usage
<p>How to install this package:</p>
`pip install .`

<p>To get the prediction:</p>
`polypsnet -i imagesource.jpg -M model_name [--c] [--g] [--json]`
 <p>Options:</p>
 `-i, --image`: Path to the image file
`-M, --model`: Model name (resnet, knn, pca)
`--c`: Show confusion matrix
`--g`: Show accuracy graph
`--json`: Save the result to a JSON file


