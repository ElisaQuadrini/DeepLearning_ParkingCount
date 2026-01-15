# Parking Lot Occupancy Estimation using Deep Learning

## Project_Faoro_Quadrini file 

This project presents a complete deep learning pipeline for automatic parking lot occupancy estimation from images, implemented in **PyTorch**. The goal is to predict the number of occupied parking spaces and to derive a binary availability decision from visual data, using a shared convolutional representation.

### Source dataset
**PKLot dataset**: a public dataset of parking lot images collected at the Universidade Federal do Paraná (Brazil). Each image includes manually annotated bounding boxes corresponding to individual parking slots, labeled as empty or occupied. These annotations are used to compute image-level occupancy counts and ratios.

### Project workflow

- **Problem formulation**  
  - **Regression task**: estimate the number of occupied parking spaces \( n_{\text{occ}} \) from a single image.  
  - **Binary classification task**: determine whether a parking lot is mostly occupied or mostly empty, using a 50% occupancy threshold.

- **Data preprocessing and target construction**  
  - COCO-style annotations are parsed to compute total slots, occupied slots, empty slots, and occupancy ratios per image.  
  - Regression targets and derived binary labels are constructed accordingly.  
  - Images with zero available slots are excluded from evaluation to avoid ill-defined relative metrics.

- **Model architecture (PyTorch)**  
  - A **ResNet-18 backbone** implemented in PyTorch is used as a shared feature extractor, producing a 512-dimensional representation via global average pooling.  
  - A **regression head** composed of a single linear layer maps features to a scalar occupancy estimate.  
  - A **classification head** is trained on top of the frozen regression backbone to perform binary occupancy prediction.

- **Training strategy**  
  - Regression optimized using **Mean Squared Error (MSE)** loss, classification optimized using **Binary Cross-Entropy (BCE)**.  
  - Explicit **Kaiming (He) weight initialization** is applied to convolutional and linear layers, with batch normalization layers initialized to unit scale and zero bias.  
  - Optimization is performed with **Adam**, combined with **learning rate warm-up** and **cosine annealing scheduling**.  
  - **Early stopping** based on validation performance is used to select the best model checkpoint.

- **Learning rate analysis**  
  - A **Learning Rate Finder** is employed prior to training to identify a stable learning rate range for optimization.

- **Model evaluation**  
  - The regression model is evaluated on a held-out test set under inference mode (`model.eval()` and `torch.no_grad()`).  
  - Predicted vs true occupancy plots show an approximately linear relationship, indicating good calibration across different parking sizes.  
  - The classification model achieves high Accuracy, Precision, Recall, and F1-score, confirming reliable discrimination between mostly empty and mostly occupied scenarios.

- **Interpretability**  
  - **Grad-CAM** is applied to the last convolutional layer of the ResNet backbone to identify image regions contributing most to the predicted occupancy.  
  - Bounding box visualizations are used exclusively for qualitative inspection and annotation sanity checks, without influencing inference.

### References

- A Theoretical Framework for Back-Propagation (Lecun, 1988)
- PyTorch documentation: https://docs.pytorch.org/vision/stable/transforms.html#torchvision.transforms.ColorJitter
- Deep Residual Learning for Image Recognition (He, 2015)
- Cyclical Learning Rates for Training Neural Networks (Leslie Smith, 2015)
- Ablation-cam: Visual explanations for deep convolutional network via gradient-free localization (Desai & Ramaswamy, 2020)

With the contribution of my collegue @albertoedoardofaoro
