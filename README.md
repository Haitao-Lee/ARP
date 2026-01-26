# ARPFlow: Natural Growth-Simulated Flow Matching for Alveolar Ridge Remodeling

Official implementation of the paper: **"ARPFlow: Natural Growth-Simulated Flow Matching Supporting Precise Post-preservation Alveolar Ridge Morphology Remodeling"**.

---

## 📢 Important Notice: Refactoring in Progress (to be updated)
> [!CAUTION]
> **The codebase is currently undergoing a major refactoring and optimization phase.**
> We are cleaning up the logic and improving the modularity to ensure the highest code quality for the open-source community. Please expect frequent updates and potential breaking changes in the short term.

---

## 🌟 Overview
[cite_start]ARPFlow is a physiology-inspired generative framework designed to predict the 3D healed morphology of the alveolar ridge six months after tooth extraction[cite: 6, 85]. [cite_start]By simulating natural growth and resorption dynamics, it provides a "real-time" clinical decision-making tool to determine if additional bone grafting is necessary before the actual surgery[cite: 7, 50].

![Clinical Workflow Contrast](你的图片路径/image.png)

[cite_start]This novel paradigm addresses the limitations of the traditional approach—such as the prolonged 6-month waiting period and increased treatment burden—by enabling clinicians to assess the final healing outcome preoperatively[cite: 48, 51].



### Key Contributions:
* **Natural Growth-Simulated Sampler (NGS):** A nonlinear sampler that mimics the physiological healing process of extraction sockets to eliminate "socket underfilling".
* **Physical-informed Self-correcting Solver (PSS):** An integral solver that integrates physical constraints at each step to repair irregular fissures.
* **3D Geometry-aware Loss (3DGL):** A specialized loss function that mitigates abnormal surface protrusions and ensures fine-grained morphological control.


---

## 📝 Citation
If you find this research or code useful, please cite our work:

```bibtex
@article{li2025arpflow,
  title={ARPFlow: Natural Growth-Simulated Flow Matching Supporting Precise Post-preservation Alveolar Ridge Morphology Remodeling},
  author={Haitao Li, Xinbo Yu, Yixin Shan, Jiangchang Xu, Puxun Tu, Feng Wang, Yiqun Wu, Xiaojun Chen},
  journal={Journal of LaTeX Class Files / IEEE},
  volume={XX},
  number={XX},
  year={2025}
}
