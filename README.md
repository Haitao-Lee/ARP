# ARPFlow: Natural Growth-Simulated Flow Matching for Alveolar Ridge Remodeling

Official implementation of the paper: **"ARPFlow: Natural Growth-Simulated Flow Matching Supporting Precise Post-preservation Alveolar Ridge Morphology Remodeling"**.

---

## 📢 Important Notice: Refactoring in Progress (to be updated)
> [!CAUTION]
> **The codebase is currently undergoing a major refactoring and optimization phase.**
> We are cleaning up the logic and improving the modularity to ensure the highest code quality for the open-source community. Please expect frequent updates and potential breaking changes in the short term.

---

## 🌟 Overview
ARPFlow is a physiology-inspired generative framework designed to predict the 3D healed morphology of the alveolar ridge six months after tooth extraction. By simulating natural growth and resorption dynamics, it provides a "real-time" clinical decision-making tool to determine if additional bone grafting is necessary before the actual surgery.

![Clinical Workflow Contrast](fig/fig2.png)

This novel paradigm addresses the limitations of the traditional approach—such as the prolonged 6-month waiting period and increased treatment burden—by enabling clinicians to assess the final healing outcome preoperatively.



### Key Contributions:
* **Natural Growth-Simulated Sampler (NGS):** A nonlinear sampler that mimics the physiological healing process of extraction sockets to eliminate "socket underfilling".
* **Physical-informed Self-correcting Solver (PSS):** An integral solver that integrates physical constraints at each step to repair irregular fissures.
* **3D Geometry-aware Loss (3DGL):** A specialized loss function that mitigates abnormal surface protrusions and ensures fine-grained morphological control.

## 🦷 Performance Comparison
Qualitative comparison of ARPFlow against SOTA generative models across various clinical cases.
![Clinical Workflow Contrast](fig/fig5.png)


---

## 📝 Citation
If you find this research or code useful, please cite our work:

```bibtex (to be updated)
@article{li2025arpflow,
  title={ARPFlow: Natural Growth-Simulated Flow Matching Supporting Precise Post-preservation Alveolar Ridge Morphology Remodeling},
  author={Haitao Li, Xinbo Yu, Yixin Shan, Jiangchang Xu, Puxun Tu, Feng Wang, Yiqun Wu, Xiaojun Chen},
  year={2026}
}
