1. Introduce the Hugging Face Hub, dataset loading, and model cards. Implement convolution and max-pooling using NumPy. Explore kernel size, stride, and padding, and build a basic CNN for CIFAR-10 classification.

Python code: [1_huggingface_intro.py](01_HuggingFace_CNN_Fundamentals/1_huggingface_intro.py), [2_numpy_convolution.py](01_HuggingFace_CNN_Fundamentals/2_numpy_convolution.py), [3_numpy_maxpooling.py](01_HuggingFace_CNN_Fundamentals/3_numpy_maxpooling.py), [4_cnn_cifar10.py](01_HuggingFace_CNN_Fundamentals/4_cnn_cifar10.py)

Expected output: [cifar10_samples.png](01_HuggingFace_CNN_Fundamentals/cifar10_samples.png), [2_numpy_convolution_output.txt](01_HuggingFace_CNN_Fundamentals/2_numpy_convolution_output.txt), [3_numpy_maxpooling_output.txt](01_HuggingFace_CNN_Fundamentals/3_numpy_maxpooling_output.txt), [cifar10_cnn.pth](01_HuggingFace_CNN_Fundamentals/cifar10_cnn.pth)

2. Implement residual connections and compare plain and residual CNNs. Apply data augmentation and batch normalization. Using a pretrained lightweight CNN, compare frozen feature extraction with partial fine-tuning on a CIFAR-10 subset. Visualize feature maps and Grad-CAM explanations.

Python code: [5_residual_transfer_learning.py](02_Residual_Transfer_Learning/5_residual_transfer_learning.py)

Expected output: [transfer_learning_comparison.png](02_Residual_Transfer_Learning/transfer_learning_comparison.png), [feature_maps.png](02_Residual_Transfer_Learning/feature_maps.png), [gradcam_visualization.png](02_Residual_Transfer_Learning/gradcam_visualization.png)

3. Build a multi-kernel 1D CNN for AG News text classification and compare it with a mean-pooled embedding baseline. Implement one student-designed extension, such as character–word feature fusion, gated convolution, or robustness to spelling errors. Evaluate the contribution of the extension through an ablation.

Python code: [6_ag_news_text_classification.py](03_AG_News_Text_CNN/6_ag_news_text_classification.py)

Expected output: [ag_news_ablation.png](03_AG_News_Text_CNN/ag_news_ablation.png)

4. Implement a basic RNN and backpropagation through time using NumPy. Verify gradients numerically, visualize hidden-state evolution, and classify spoken digits using prepared MFCC sequences.

Python code: [7_numpy_rnn_mfcc.py](04_NumPy_RNN_Spoken_Digits/7_numpy_rnn_mfcc.py)

Expected output: [rnn_hidden_states.png](04_NumPy_RNN_Spoken_Digits/rnn_hidden_states.png)
