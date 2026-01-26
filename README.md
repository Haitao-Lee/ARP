# ARPFlow: Natural Growth-Simulated Flow Matching for Alveolar Ridge Remodeling

[cite_start]Official implementation of the paper: **"ARPFlow: Natural Growth-Simulated Flow Matching Supporting Precise Post-preservation Alveolar Ridge Morphology Remodeling"**[cite: 2].

---

## 📢 Important Notice: Refactoring in Progress
> [!CAUTION]
> **The codebase is currently undergoing a major refactoring and optimization phase.** > We are cleaning up the logic and improving the modularity to ensure the highest code quality for the open-source community. Please expect frequent updates and potential breaking changes in the short term.

---

## 🌟 Overview
[cite_start]ARPFlow is a physiology-inspired generative framework designed to predict the 3D healed morphology of the alveolar ridge six months after tooth extraction[cite: 4, 7, 50]. [cite_start]By simulating natural growth and resorption dynamics, it provides a "real-time" clinical decision-making tool to determine if additional bone grafting is necessary before the actual surgery[cite: 50, 51].



### [cite_start]Key Contributions[cite: 88, 89, 149]:
* [cite_start]**Natural Growth-Simulated Sampler (NGS):** A nonlinear sampler that mimics the physiological healing process of extraction sockets to eliminate "socket underfilling"[cite: 88, 169].
* [cite_start]**Physical-informed Self-correcting Solver (PSS):** An integral solver that integrates physical constraints at each step to repair irregular fissures[cite: 148, 222].
* [cite_start]**3D Geometry-aware Loss (3DGL):** A specialized loss function that mitigates abnormal surface protrusions and ensures fine-grained morphological control[cite: 149, 253].

---

## 📊 Performance
[cite_start]ARPFlow achieves State-of-the-Art (SOTA) results compared to GAN and Diffusion-based medical image synthesis models[cite: 86, 930].

| Metric | Internal (N=58) | CPC Dataset (Ext.) | TCP Dataset (Ext.) |
| :--- | :---: | :---: | :---: |
| **DICE (%)** | **91.48 ± 3.88** | **89.01 ± 6.11** | **90.11 ± 3.28** |
| **Precision (%)** | **88.83 ± 6.02** | **86.05 ± 7.62** | **86.46 ± 4.73** |
| **HD95 (mm)** | **0.75 ± 0.29** | **0.82 ± 0.39** | **0.77 ± 0.31** |
[cite_start]*(Results verified on internal and two external validation datasets [cite: 357, 361])*

---

## 🛠️ Methodology
[cite_start]The framework consists of three main stages[cite: 152]:
1.  [cite_start]**Stage I: Data Preprocessing** - Automated segmentation and spatial registration using DentalSegmentator[cite: 154, 155].
2.  [cite_start]**Stage II: Model Training** - Training the Flow Matching network with the NGS sampler[cite: 159, 162].
3.  [cite_start]**Stage III: Morphology Remodeling** - Generating high-quality predicted results using the PSS solver[cite: 164, 167].



---

## 📝 Citation
[cite_start]If you find this research or code useful, please cite our work[cite: 2]:

```bibtex
@article{li2025arpflow,
  title={ARPFlow: Natural Growth-Simulated Flow Matching Supporting Precise Post-preservation Alveolar Ridge Morphology Remodeling},
  author={Haitao Li, Xinbo Yu, Yixin Shan, Jiangchang Xu, Puxun Tu, Feng Wang, Yiqun Wu, Xiaojun Chen},
  journal={Journal of LaTeX Class Files / IEEE},
  volume={XX},
  number={XX},
  year={2025}
}
