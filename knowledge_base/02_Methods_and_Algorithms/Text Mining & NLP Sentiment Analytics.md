---
title: Text Mining & NLP Sentiment Analytics
tags: [method, nlp, text-mining, sentiment-analysis, bert]
type: method
---

# Text Mining & NLP Sentiment Analytics

Extracts actionable supply chain intelligence from unstructured external web text: Twitter/X social posts, global financial news, maritime port bulletins, and SEC 10-K disclosures.

## Pipeline Architecture
1. **Ingestion & Web Scraping**: Ingests streaming text via APIs and RSS feeds.
2. **Representation**: TF-IDF, Word2Vec, and transformer embeddings (BERT, RoBERTa, FinBERT).
3. **Sentiment & Event Extraction**: VADER sentiment scoring and domain-adapted classifier heads for disruption detection.
4. **Impact**: Detects port strikes, factory fires, and supplier insolvencies up to **48 hours earlier** than corporate ERP alerts.

---
## Connected Nodes
- **Agents**: [[Supply Chain Risk & Resilience Agent]], [[Sustainability & Circular Economy Agent]], [[Demand Forecasting Agent]]
- **Datasets**: [[Global Supply Chain Disruption & Social Media Corpus]], [[European Maritime Sustainability Text Corpus]]
- **Key Papers**:
  - [[Paper - Text Mining for SCRM (Gelastopoulos 2025)]]
  - [[Paper - Maritime Logistics Textual Analytics (Dimakis & Tsironis 2025)]]
  - [[Paper - Hybrid ML Demand Forecasting (Sheikh et al. 2025)]]
