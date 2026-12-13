# References

Papers behind the df-augment image techniques and the evaluation setup.
Citations are in APA style, with arXiv IDs and BibTeX below for the report.

## Augmentation techniques

| Technique | Citation | What we take from it |
|---|---|---|
| `trivial_augment` | Müller, S. G., & Hutter, F. (2021). TrivialAugment: Tuning-free yet state-of-the-art data augmentation. In *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)* (pp. 774–782). arXiv:2103.10158 | One random operation at a random strength per image. |
| (strength ranges for `trivial_augment`) | Cubuk, E. D., Zoph, B., Shlens, J., & Le, Q. V. (2020). RandAugment: Practical automated data augmentation with a reduced search space. In *Advances in Neural Information Processing Systems 33 (NeurIPS)*. arXiv:1909.13719 | The standard operation ranges we use in place of TrivialAugment Wide's. |
| `random_erasing` | Zhong, Z., Zheng, L., Kang, G., Li, S., & Yang, Y. (2020). Random erasing data augmentation. In *Proceedings of the AAAI Conference on Artificial Intelligence, 34*(07), 13001–13008. arXiv:1708.04896 | Box area 2–40%, aspect 0.3–3.3, random-noise fill. |
| `augmix` | Hendrycks, D., Mu, N., Cubuk, E. D., Zoph, B., Gilmer, J., & Lakshminarayanan, B. (2020). AugMix: A simple data processing method to improve robustness and uncertainty. In *International Conference on Learning Representations (ICLR)*. arXiv:1912.02781 | Three chains of 1–3 ops, Dirichlet/Beta mixing, severity 3, operation list. |
| `mixup` | Zhang, H., Cisse, M., Dauphin, Y. N., & Lopez-Paz, D. (2018). mixup: Beyond empirical risk minimization. In *International Conference on Learning Representations (ICLR)*. arXiv:1710.09412 | Pixel and label interpolation with λ ~ Beta(α, α); α = 1 as in their CIFAR-10 runs. |
| `cutmix` | Yun, S., Han, D., Oh, S. J., Chun, S., Choe, J., & Yoo, Y. (2019). CutMix: Regularization strategy to train strong classifiers with localizable features. In *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)* (pp. 6023–6032). arXiv:1905.04899 | Paste a box from a second image, label weighted by box area. |
| (anchor weight in `mixup`/`cutmix`) | Berthelot, D., Carlini, N., Goodfellow, I., Papernot, N., Oliver, A., & Raffel, C. (2019). MixMatch: A holistic approach to semi-supervised learning. In *Advances in Neural Information Processing Systems 32 (NeurIPS)*. arXiv:1905.02249 | λ′ = max(λ, 1 − λ), so the first parent always dominates. |

## Background and evaluation

| Topic | Citation |
|---|---|
| Augmentation survey | Shorten, C., & Khoshgoftaar, T. M. (2019). A survey on image data augmentation for deep learning. *Journal of Big Data, 6*, Article 60. https://doi.org/10.1186/s40537-019-0197-0 |
| Why AugMix drops some ops | Hendrycks, D., & Dietterich, T. (2019). Benchmarking neural network robustness to common corruptions and perturbations. In *International Conference on Learning Representations (ICLR)*. arXiv:1903.12261 |
| Dataset | Xiao, H., Rasul, K., & Vollgraf, R. (2017). Fashion-MNIST: A novel image dataset for benchmarking machine learning algorithms. arXiv:1708.07747 |
| Dataset | Krizhevsky, A. (2009). *Learning multiple layers of features from tiny images* (Technical report). University of Toronto. (CIFAR-10; we use the 10,000-image test split from Hugging Face `uoft-cs/cifar10`.) |
| Model | He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 770–778). arXiv:1512.03385 |
| Group-aware splitting (`StratifiedGroupKFold`) | Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. |

## BibTeX

```bibtex
@inproceedings{muller2021trivialaugment,
  title     = {TrivialAugment: Tuning-free Yet State-of-the-Art Data Augmentation},
  author    = {M{\"u}ller, Samuel G. and Hutter, Frank},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages     = {774--782},
  year      = {2021}
}

@inproceedings{cubuk2020randaugment,
  title     = {RandAugment: Practical Automated Data Augmentation with a Reduced Search Space},
  author    = {Cubuk, Ekin D. and Zoph, Barret and Shlens, Jonathon and Le, Quoc V.},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {33},
  year      = {2020}
}

@inproceedings{zhong2020random,
  title     = {Random Erasing Data Augmentation},
  author    = {Zhong, Zhun and Zheng, Liang and Kang, Guoliang and Li, Shaozi and Yang, Yi},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {34},
  number    = {07},
  pages     = {13001--13008},
  year      = {2020}
}

@inproceedings{hendrycks2020augmix,
  title     = {AugMix: A Simple Data Processing Method to Improve Robustness and Uncertainty},
  author    = {Hendrycks, Dan and Mu, Norman and Cubuk, Ekin D. and Zoph, Barret and Gilmer, Justin and Lakshminarayanan, Balaji},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2020}
}

@inproceedings{zhang2018mixup,
  title     = {mixup: Beyond Empirical Risk Minimization},
  author    = {Zhang, Hongyi and Cisse, Moustapha and Dauphin, Yann N. and Lopez-Paz, David},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2018}
}

@inproceedings{yun2019cutmix,
  title     = {CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features},
  author    = {Yun, Sangdoo and Han, Dongyoon and Oh, Seong Joon and Chun, Sanghyuk and Choe, Junsuk and Yoo, Youngjoon},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages     = {6023--6032},
  year      = {2019}
}

@inproceedings{berthelot2019mixmatch,
  title     = {MixMatch: A Holistic Approach to Semi-Supervised Learning},
  author    = {Berthelot, David and Carlini, Nicholas and Goodfellow, Ian and Papernot, Nicolas and Oliver, Avital and Raffel, Colin},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {32},
  year      = {2019}
}

@article{shorten2019survey,
  title   = {A Survey on Image Data Augmentation for Deep Learning},
  author  = {Shorten, Connor and Khoshgoftaar, Taghi M.},
  journal = {Journal of Big Data},
  volume  = {6},
  pages   = {60},
  year    = {2019},
  doi     = {10.1186/s40537-019-0197-0}
}

@inproceedings{hendrycks2019benchmarking,
  title     = {Benchmarking Neural Network Robustness to Common Corruptions and Perturbations},
  author    = {Hendrycks, Dan and Dietterich, Thomas},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2019}
}

@article{xiao2017fashion,
  title   = {Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms},
  author  = {Xiao, Han and Rasul, Kashif and Vollgraf, Roland},
  journal = {arXiv preprint arXiv:1708.07747},
  year    = {2017}
}

@techreport{krizhevsky2009learning,
  title       = {Learning Multiple Layers of Features from Tiny Images},
  author      = {Krizhevsky, Alex},
  institution = {University of Toronto},
  year        = {2009}
}

@inproceedings{he2016deep,
  title     = {Deep Residual Learning for Image Recognition},
  author    = {He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian},
  booktitle = {Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {770--778},
  year      = {2016}
}

@article{pedregosa2011scikit,
  title   = {Scikit-learn: Machine Learning in {P}ython},
  author  = {Pedregosa, F. and Varoquaux, G. and Gramfort, A. and Michel, V. and Thirion, B. and Grisel, O. and Blondel, M. and Prettenhofer, P. and Weiss, R. and Dubourg, V. and Vanderplas, J. and Passos, A. and Cournapeau, D. and Brucher, M. and Perrot, M. and Duchesnay, E.},
  journal = {Journal of Machine Learning Research},
  volume  = {12},
  pages   = {2825--2830},
  year    = {2011}
}
```
