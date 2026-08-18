# GASGG: Geography-Aware Scene Graph Generation for Remote Sensing Imagery

This is the open source code for the paper **GASGG: Geography-Aware Scene Graph Generation for Remote Sensing Imagery**

## 📢 Latest Updates

🔥 **2026-08-18**: We release the source code of GASGG.

---

## 📌 Introduction

Remote sensing scene graph generation (SGG) aims to detect geographic entities together with their spatial relationships (e.g., building adjacent to road, bridge crossing river), providing a structured semantic representation for high-level Earth observation understanding. However, existing SGG methods are primarily developed for natural images, where relation reasoning mainly relies on visual appearance or object interactions, whereas remote sensing relationships are instead shaped by geospatial regularity, making accurate relation reasoning particularly challenging. To address this challenge, we propose GASGG, a geography-aware scene graph generation framework that progressively enhances graph-based relation reasoning from geometry-preserving representation learning to geography-guided relation inference. Specifically, relation representations are first learned by a locality-preserving graph neural network that effectively aggregates semantic context while maintaining discriminative local spatial structures. Building upon geometry-aware representations, a gated message propagation strategy further regulates contextual information flow to suppress unreasonable interactions during graph reasoning. Finally, a geographic co-occurrence prior is dynamically incorporated into relation prediction to inject remote sensing spatial priors and encourage geographically plausible entity–relation combinations. Extensive experiments on the STAR and ReCon1M benchmarks demonstrate that GASGG consistently outperforms state-of-the-art methods under PredCls, SGCls, and SGDet settings, yielding up to 7.4% and 6.4% improvements in SGDet Recall@100 over previous methods on STAR and ReCon1M, respectively, validating geography-aware relation reasoning as an effective paradigm for geographically grounded remote sensing scene understanding.

![GASGG Visualization](fig.png)
---

## 🛠️ Installation

```bash
# download the SGG_ToolKit project manually or via git.
git clone https://github.com/lizy-sysu/GASGG.git
cd SGG_ToolKit

conda create -n SGG_ToolKit python=3.8  
conda activate SGG_ToolKit

conda install ipython scipy h5py
pip install ninja yacs cython matplotlib tqdm opencv-python overrides shapely ipdb

# Installing torch, after my attempts, is more successful with pip than conda!, the installation commands can be found here: https://pytorch.org/get-started/previous-versions/
pip install torch==1.7.1+cu110 torchvision==0.8.2+cu110 torchaudio==0.7.2 -f https://download.pytorch.org/whl/torch_stable.html

# Compile cocoapi and apex, the same as https://github.com/KaihuaTang/Scene-Graph-Benchmark.pytorch
download cocoapi.zip in https://huggingface.co/Zhuzi24/STAR_OBJ_REL_WEIGHTS/tree/main, then unzip it # git clone https://github.com/cocodataset/cocoapi.git, can try multiple times or check the network and if it fails
cd cocoapi/PythonAPI
python setup.py build_ext install

download apex.zip in https://huggingface.co/Zhuzi24/STAR_OBJ_REL_WEIGHTS/tree/main, then unzip it # git clone https://github.com/NVIDIA/apex.git, can try multiple times or check the network and if it fails
cd apex
# "python setup.py install --cuda_ext --cpp_ext" will limit the specific version, designed to modify the setup.py, after trying it will work
python setup.py install 

 pip install torch-geometric==2.0.4  torch-scatter==2.0.7 torch-sparse==0.6.9 
 pip install numpy==1.23.5

# Overall compilation
python setup.py build develop

# need to install mmrotate and mmdetection for STAR dataset
cd mmrote_RS
pip install openmim
mim install mmcv-full==1.7.1 
mim install mmdet==2.26.0
pip install -r requirements/build.txt
pip install -v -e .

Please make sure that the installed PyTorch, CUDA, GCC/G++, MMCV, MMDetection, and MMRotate versions are compatible with each other.

If you encounter any issues during installation, please refer to https://github.com/Zhuzi24/SGG-ToolKit for additional installation instructions and troubleshooting guidance.
```
---

## 🔖 Dataset
GASGG is evaluated on remote sensing scene graph generation datasets, including:

- **STAR**
- **ReCon1M**

Please prepare the datasets according to the corresponding dataset organization and configuration files before testing.

The dataset paths should be correctly specified in the configuration files, including image, annotation, and pretrained object detection model paths.

---

## 🧪 Testing

After preparing the environment, datasets, and pretrained models, the trained GASGG models can be evaluated using the scripts provided in:

```text
Scripts/
```

### PredCls

```bash
bash Scripts/LOBB_GASGG_predcls_test.sh
```

### SGCls

```bash
bash Scripts/LOBB_GASGG_sgcls_test.sh
```

### SGDet

```bash
bash Scripts/LOBB_GASGG_sgdet_test.sh
```

Before testing, please check the following settings in the corresponding scripts and configuration files:

```text
Dataset path
Pretrained object detection model
Trained GASGG checkpoint
Output directory
CUDA_VISIBLE_DEVICES
```

---

## 🔑 Pretrained Models

Pretrained GASGG models will be released after the paper is published.

| Dataset | Task | Model |
|---------|------|-------|
| STAR | PredCls | Coming soon |
| STAR | SGCls | Coming soon |
| STAR | SGDet | Coming soon |
| ReCon1M | PredCls | Coming soon |
| ReCon1M | SGCls | Coming soon |
| ReCon1M | SGDet | Coming soon |


---

## ✒️ Citation

If you find GASGG useful for your research, please consider citing our work:

```bibtex
@article{GASGG,
  title   = {GASGG: Geography-Aware Scene Graph Generation for Remote Sensing Imagery},
  author  = {Zeyu Li},
  journal = {IEEE Transactions on Image Processing},
  year    = {2026}
}
```

---

## 🙏 Acknowledgment

Our code is based on the following open-source projects:

- [Scene-Graph-Benchmark.pytorch](https://github.com/KaihuaTang/Scene-Graph-Benchmark.pytorch)
- [SGG-ToolKit](https://github.com/Zhuzi24/SGG-ToolKit)

We sincerely thank the authors and contributors of these projects.

---

## 📄 License

This project is released under the **Apache License 2.0**. Parts of this project are based on other open-source projects and are subject to their respective licenses.
