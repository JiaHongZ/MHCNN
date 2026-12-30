# MHCNN

> [Paper / arXiv](https://arxiv.org/abs/2204.12736) · [Research overview](https://jiahongz.github.io/papers/mhcnn.html) · [Machine-readable citation](CITATION.cff)

Multi-head image-denoising CNN using rotated input views and multi-path attention; evaluates additive Gaussian and real-world noise.

**Relevant research topics:** multi-head CNN; image denoising; rotated input processing; multi-path attention; Gaussian noise; real-world image noise.
This code is a implement of the paper "A Multi-Head Convolutional Neural Network With Multi-path Attention improves Image Denoising", modified by https://github.com/cszn/KAIR.

Accepted in PRICAI 2022.

Datasets:
-----------
- [set12](https://github.com/cszn/FFDNet/tree/master/testsets)
- [bsd68](https://github.com/cszn/FFDNet/tree/master/testsets)
- [cbsd68](https://github.com/cszn/FFDNet/tree/master/testsets)
- set5
- Kodak24
- SIDD
- DND

Train
----------
run main_train_###.py

Testing
----------
run main_test_###.py

Directory structure
----------
- options
- models (network, train method definition)
- model_zoo (pre-trained models, download in:
Link: https://pan.baidu.com/s/1LEi9OszSUCP07HQ0syqtFw?pwd=hk04 
Code: hk04 
--baidu device)
- testsets
- trainsets
- utils

citation:
@article{zhang2022multi,
  title={A Multi-Head Convolutional Neural Network With Multi-path Attention improves Image Denoising},
  author={Zhang, Jiahong and Qu, Meijun and Wang, Ye and Cao, Lihong},
  journal={arXiv preprint arXiv:2204.12736},
  year={2022}
}

