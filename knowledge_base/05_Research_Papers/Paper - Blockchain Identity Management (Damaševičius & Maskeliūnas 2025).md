---
title: "Paper - Blockchain Identity Management (Damaševičius & Maskeliūnas 2025)"
authors: "Robertas Damasevicius, Rytis Maskeliunas"
year: 2025
journal: "Supply Chain Analytics (Vol 9, Article 100089)"
publication: "Elsevier (ScienceDirect)"
doi: "https://doi.org/10.1016/j.sca.2025.100089"
tags: [paper, research, supply-chain, review]
type: paper
---

# Paper - Blockchain Identity Management (Damaševičius & Maskeliūnas 2025)

## 📌 Bibliographic Metadata
- **Authors:** Robertas Damasevicius, Rytis Maskeliunas
- **Publication Year:** 2025
- **Journal / Venue:** Supply Chain Analytics (Vol 9, Article 100089)
- **Publisher / Model:** Elsevier (ScienceDirect)
- **Institutional Location:** Kaunas University of Technology & Vytautas Magnus University, Kaunas, Lithuania
- **Article DOI / Link:** [https://doi.org/10.1016/j.sca.2025.100089](https://doi.org/10.1016/j.sca.2025.100089)
- **Code & Repository:** Hyperledger chaincode and smart contract repository published on GitHub
- **Dataset Source:** Simulated forestry supply chain testbed calibrated with Lithuanian State Forest Enterprise data

---

## 🔬 Dataset & Data Points
10,000 simulated timber batch transactions across 15 forestry echelons (harvesting, sawmills, pulp mills, retail furniture)

---

## 🛠️ Methodological Approach
Blockchain-enabled Self-Sovereign Identity (SSI), Verifiable Credentials (W3C standard), Smart Contracts (Hyperledger Fabric 2.4), Cryptographic Merkle Tree verification

---

## 📥 Input & Output Parameter Schema
### Input Parameters:
Timber geolocation coordinates, FSC certification credentials, tree species DNA barcodes, harvester cryptographic private keys, chain-of-custody transfer logs

### Output Parameters:
Smart contract execution latency (ms), gas consumption, transaction throughput (TPS), verifiable identity validation rate, counterfeit detection probability

---

## 📊 Empirical Findings & Benchmark Results
Hyperledger Fabric implementation achieved transaction throughput of 480 TPS with sub-second verification (420 ms); eliminated fraudulent chain-of-custody claims with 100% detection of counterfeit credentials

---

## 🏗️ Implementation & Architectural Architecture
Architecture written in Solidity and Go for Hyperledger Fabric 2.4; decentralized identity managed via DID-Method-Web and verifiable presentation cryptographic proofs.

---

## ⚠️ Research Gaps & Identified Limitations
Requires high technical literacy and internet connectivity in remote forest harvesting sites; 'garbage in, garbage out' oracle vulnerability if fraudulent physical logs are entered at harvesting.

---

## 🔗 Network Graph Connections
### Connected Autonomous Agents
- [[Identity & Provenance Agent]]
- [[Sustainability & Circular Economy Agent]]

### Connected Methods & Algorithms
- [[Blockchain Self-Sovereign Identity & Smart Contracts]]

### Connected Benchmark Datasets
- [[Manufacturing Tile LCA Energy Dataset]]

### Evaluated Performance Metrics
- [[Risk & Resilience Metrics (TTR, Vulnerability Index, Disruption Absorption)]]

### Critical Research Gaps
- [[Synthetic Sensor Data & Hardware Validation Gap]]
