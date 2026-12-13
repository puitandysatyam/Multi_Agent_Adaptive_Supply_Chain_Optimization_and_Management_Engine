---
title: "Paper - MARIOD Multi-Agent Reinforcement Learning (Yang et al. 2025)"
authors: "Yongbin Yang, Mengdie Wang, Jiyuan Wang, Pan Li, Mengjie Zhou"
year: 2025
journal: "Sensors (Vol 25, Issue 8, Article 2428)"
publication: "MDPI (Open Access, CC BY 4.0)"
doi: "https://doi.org/10.3390/s25082428"
tags: [paper, research, supply-chain, review]
type: paper
---

# Paper - MARIOD Multi-Agent Reinforcement Learning (Yang et al. 2025)

## 📌 Bibliographic Metadata
- **Authors:** Yongbin Yang, Mengdie Wang, Jiyuan Wang, Pan Li, Mengjie Zhou
- **Publication Year:** 2025
- **Journal / Venue:** Sensors (Vol 25, Issue 8, Article 2428)
- **Publisher / Model:** MDPI (Open Access, CC BY 4.0)
- **Institutional Location:** USC (USA), Duke University (USA), Shanghai Lixin University (China), University of Hull (UK), University of Bristol (UK)
- **Article DOI / Link:** [https://doi.org/10.3390/s25082428](https://doi.org/10.3390/s25082428)
- **Code & Repository:** Code and model checkpoints available upon request to corresponding author
- **Dataset Source:** Dunnhumby Complete Journey, Kaggle Corporación Favorita, UCI Machine Learning Repository

---

## 🔬 Dataset & Data Points
>177 Million transactions (Dunnhumby 2.5M, Favorita 174M, UCI 541k) across 146 stores and 80k+ SKUs

---

## 🛠️ Methodological Approach
MARIOD: Multi-Modal Transformer with Cross-Modal Attention combined with Hierarchical Multi-Agent RL (Dec-POMDP) across Corporate, DC, and Store levels via Hierarchical PPO

---

## 📥 Input & Output Parameter Schema
### Input Parameters:
Multi-modal state: on-shelf/backroom/in-transit inventory, historical sales series, promotions (discounts, BOGO, placement), IoT telemetry (RFID, smart shelf load cells, IR footfall, temperature), competitor pricing, oil prices

### Output Parameters:
Multi-horizon demand forecasts (y_hat_{t+1:t+h}), quantile prediction intervals, replenishment order quantities (q_i^t), lateral inventory transshipments (r_{j->i}^t)

---

## 📊 Empirical Findings & Benchmark Results
MAPE 15.6% (18.2% lower than TFT at 17.2%, 35.8% lower than SARIMA); Service level 96.5% (vs H-MARL 94.8%); Stockout rate 3.5% (vs H-MARL 5.2%); Turnover 14.3; Training time 38.5 hrs (12.1% faster); Inference 156 ms

---

## 🏗️ Implementation & Architectural Architecture
PyTorch 1.12.0 distributed across 8x NVIDIA A100 GPUs (80GB VRAM); 6 encoder/decoder layers, 8 heads, d_model=512; Dec-POMDP with Graph Attention; joint loss L = alpha*L_forecast + (1-alpha)*L_inventory.

---

## ⚠️ Research Gaps & Identified Limitations
Synthetic augmentation of fine-grained sensor data; assumes uncorrupted sensor connectivity without evaluating hardware packet loss or drift; simplified 3-tier hierarchy omitting omni-channel BOPIS.

---

## 🔗 Network Graph Connections
### Connected Autonomous Agents
- [[Demand Forecasting Agent]]
- [[Inventory Optimization Agent]]

### Connected Methods & Algorithms
- [[Multi-Agent Deep Reinforcement Learning (MARL)]]
- [[Multi-Modal Transformers & Cross-Modal Attention]]
- [[Decentralized Partially Observable MDP (Dec-POMDP)]]

### Connected Benchmark Datasets
- [[Dunnhumby Complete Journey Dataset]]
- [[Corporación Favorita Grocery Dataset]]
- [[UCI Online Retail Dataset]]

### Evaluated Performance Metrics
- [[Forecasting Accuracy Metrics (MAPE, RMSE, sMAPE, CRPS)]]
- [[Inventory Control Metrics (Service Level, Stockout Rate, Turnover)]]

### Critical Research Gaps
- [[Synthetic Sensor Data & Hardware Validation Gap]]
- [[Cold-Start & Zero-Shot SKU Generalization Gap]]
- [[Multi-Echelon Stochastic Lead Time & Reverse Logistics Gap]]
