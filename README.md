# 深度學習專案集

本專案集收錄三項深度學習課程實作，分別涵蓋電腦視覺（CNN）、自然語言處理（BERT）與強化學習（Q-learning）。三項皆由本人獨立完成，包含資料前處理、模型設計、訓練與結果分析。

每份 Notebook 均保留完整執行結果，可直接於 GitHub 瀏覽，或透過 Colab 徽章開啟。

| 專案 | 領域 | 方法 | 結果 |
|---|---|---|---|
| [名畫作者辨識](#1-名畫作者辨識cnn) | 電腦視覺 | 自建 CNN（TensorFlow / Keras） | 50 位畫家分類，測試準確率 34.6%（隨機猜約 2%） |
| [電影評論情緒分析](#2-電影評論情緒分析bert) | 自然語言處理 | BERT 微調（PyTorch / Hugging Face） | 驗證集準確率 91.6%、測試準確率 89.0% |
| [迷宮尋寶](#3-迷宮尋寶q-learning) | 強化學習 | Q-learning | 穩定在約 92～97 步內抵達終點並取得 4 個寶藏；最佳一回合取得全部 5 個 |

---

## 1. 名畫作者辨識（CNN）
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lien-123/deep-learning-projects/blob/main/01-artist-classification-cnn/artist_classification_cnn.ipynb)
Notebook：[artist_classification_cnn.ipynb](01-artist-classification-cnn/artist_classification_cnn.ipynb)

**任務**：從畫作圖片辨識出是 50 位畫家中的哪一位（資料集：Kaggle *Best Artworks of All Time*）。

**方法**
- 資料前處理：從檔名取出畫家標籤 → 轉數字 → One-hot 編碼；圖片統一為 224×224 並正規化到 [0, 1]
- 用 `tf.data` 建立資料管線（shuffle、batch、prefetch），80/20 切分訓練與驗證集
- 不使用預訓練模型，自行設計 CNN：4 層 Conv2D + MaxPooling，接 Dense(512) 與 Dropout(0.5)
- Adam 優化器訓練 30 個 epoch

**結果與分析**
- 測試準確率 **34.6%**，50 類別隨機猜測約為 2%
- 訓練準確率達 95%，但驗證準確率停在約 35%，顯示模型明顯過擬合
- 可改進方向：資料增強（翻轉、裁切、色彩抖動）、`class_weight` 處理類別不平衡、Early Stopping、Batch Normalization

---

## 2. 電影評論情緒分析（BERT）
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lien-123/deep-learning-projects/blob/main/02-sentiment-analysis-bert/sentiment_analysis_bert.ipynb)
Notebook：[sentiment_analysis_bert.ipynb](02-sentiment-analysis-bert/sentiment_analysis_bert.ipynb)

**任務**：判斷 IMDb 電影評論是正面還是負面（二元分類）。

**方法**
- 合併 IMDb 原始的 train / test 共 5 萬筆，重新以 8:1:1 切分為訓練、驗證、測試集
- 自訂 PyTorch `Dataset`，以 `bert-base-uncased` tokenizer 處理（max_len = 256）
- 自建 `BertClassifier`：取 BERT 的句子表示（pooled output）→ Dropout → 線性分類層
- Adam + Linear warmup scheduler，learning rate 2e-5，訓練 3 個 epoch
- 自行實作訓練迴圈與 Accuracy、F1、Recall、Precision 評估

**結果**
| | Accuracy | F1 | Recall | Precision |
|---|---|---|---|---|
| 驗證集（epoch 3） | 0.916 | 0.913 | 0.917 | 0.914 |

抽樣 500 筆測試資料的準確率為 **89.0%**。

---

## 3. 迷宮尋寶（Q-learning）
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lien-123/deep-learning-projects/blob/main/03-maze-q-learning/maze_q_learning.ipynb)
Notebook：[maze_q_learning.ipynb](03-maze-q-learning/maze_q_learning.ipynb)

**任務**：在 21×11 的迷宮中，從左上角走到右下角，途中盡量收集 5 個寶藏。

**方法**
- **狀態設計**：狀態 =（位置, 已收集寶藏的位元遮罩），共 231 × 2⁵ 個狀態，讓 agent 能記住哪些寶藏已經拿過
- **獎勵設計**：每步 −1、撞牆 −10、走回頭路 −2、拿到寶藏 +200、抵達終點 +500，再依寶藏數額外加分
- **探索策略**：ε-greedy，前 200 回合多探索，之後逐步提高到 0.97 轉為利用
- 參數：α = 0.1、γ = 0.99、共 1000 回合

**結果**：訓練後期每回合穩定在約 92～97 步內抵達終點並取得 4 個寶藏；訓練過程中最佳一回合取得全部 5 個寶藏。

---

## 學習心得

三項實作分別練習了從零設計模型、微調預訓練語言模型，以及設計強化學習的狀態與獎勵。其中名畫辨識的過擬合問題，讓我體會到資料品質與資料量對模型表現的影響，往往大於模型架構本身。

## 技術棧
Python · TensorFlow / Keras · PyTorch · Hugging Face Transformers · scikit-learn · pandas · NumPy · Matplotlib · Google Colab
