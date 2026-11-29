# Apple Stock Movement Prediction Using Deep Learning and News Sentiment

**Authors:** Eli Idiculla and Riya Dsouza  
**Course:** DS 340W — The Pennsylvania State University

## Overview

Can a simpler deep learning model predict stock movements as well as more complex models? Does adding financial news help?

This project compares Gated Recurrent Units (GRU), Long Short-Term Memory (LSTM), and Transformer models using Apple (AAPL) stock market data and financial news from 2013 to 2022. Rather than predicting the exact dollar price of a stock, we focus on whether the price will rise or fall and how much it may fluctuate.

**Main finding:** GRU was the best deep learning model for predicting next-day volatility in the final test, but a simpler ridge regression model performed even better. None of the models consistently predicted price direction better than basic benchmarks, and news sentiment did not consistently improve predictions.

## Research questions

1. Can GRU match or outperform LSTM and Transformer when predicting Apple's next-day stock direction?
2. Can GRU match or outperform these models when predicting next-day volatility?
3. Does adding financial news sentiment improve predictions beyond historical market data alone?
4. As an exploratory question, does news sentiment help predict stock direction five trading days ahead?

## Repository contents

| File | Description |
| --- | --- |
| `AAPL New Sentiment 2013-2023.csv` | Financial news records with precomputed FinBERT sentiment scores. Despite the filename, the supplied research dataset covers 2013–2022. |
| `Apple Dataset.csv` | Historical Apple stock prices and trading volume. |
| `Novel Approach` | Main project code containing data preparation, model training, evaluation, and visualizations. |

## Datasets

### Historical stock market data

- **Source:** Yahoo Finance, accessed through `yfinance`.
- **Period:** January 2, 2013 – December 30, 2022.
- **Size:** 2,518 trading days.
- **Columns:** `Date`, `Open`, `High`, `Low`, `Close`, and `Volume`.

The notebook downloads historical prices directly from Yahoo Finance. The included price CSV is a reference copy and is not automatically loaded by the current notebook.

### Financial news and sentiment

- **Period:** January 4, 2013 – December 31, 2022.
- **Size:** 10,218 news records.
- **Sources:** Alpaca (9,749 records) and The New York Times (469 records).

The news dataset contains publication dates, headlines, source names, relevant text, sentiment probabilities, a numerical sentiment score, and a sentiment label.

FinBERT is a language model designed to understand financial text. It estimates whether financial news is positive, negative, or neutral. The continuous sentiment score is calculated as:

`Sentiment = Positive probability - Negative probability`

Scores range from -1 (negative) to +1 (positive), with values near zero indicating little net sentiment. The dataset includes 3,542 positive, 3,615 negative, and 3,061 neutral records.

The prediction notebook uses existing sentiment scores; it does not collect the original articles or run FinBERT itself.

## How the project works

### 1. Prepare the data

The notebook creates seven historical market features:

- Daily returns, overnight price gaps, and intraday returns.
- Daily trading range, five-day volatility, and twenty-day volatility.
- Trading volume relative to its recent average.

It also creates five news features: average sentiment, sentiment disagreement, sentiment intensity, relative news frequency, and smoothed sentiment.

News is assigned to the first trading day on or after its publication date. Each model receives a window of the previous 20 trading days, ending on the day the prediction is made. After preprocessing, 2,474 usable samples remain.

### 2. Define the prediction tasks

| Task | What it predicts |
| --- | --- |
| `dir1` | Whether the next trading day's closing price will be higher than today's. |
| `vol1` | How much the next day's trading range will differ from its recent 20-day average. |
| `dir5` | Whether the closing price five trading days later will be higher than today's (exploratory). |

Volatility here refers to a continuous change in the logarithmic relative high-low trading range, not a prediction of the exact stock price or a simple up/down volatility label.

### 3. Compare the models

| Model | Role |
| --- | --- |
| GRU | Main architecture of interest; a recurrent neural network with a simpler gating structure than LSTM. |
| LSTM | Recurrent neural network designed to retain useful information across time steps. |
| Transformer | Attention-based neural network that learns relationships across time steps. |
| Logistic regression | Traditional comparison model for direction prediction. |
| Ridge regression | Traditional comparison model for volatility prediction. |

Each architecture is tested in two versions: **price only** (seven features) and **price + news** (twelve features). Comparing these versions helps isolate the added value of sentiment. Simple benchmarks, such as predicting the most common historical direction or using the recent average trading range, are included as well.

### 4. Evaluate in chronological order

We use walk-forward evaluation rather than randomly splitting the data. Models train on earlier data and predict later periods, with the training window expanding after each fold.

The first 40% of samples form the initial training window. The most recent 15% of eligible pre-test observations are held out for validation and early stopping.

| Fold | Approximate test period | Purpose |
| --- | --- | --- |
| 1 | Feb 2017 – Apr 2018 | Development |
| 2 | Apr 2018 – Jun 2019 | Development |
| 3 | Jun 2019 – Aug 2020 | Development |
| 4 | Aug 2020 – Oct 2021 | Development |
| 5 | Oct 2021 – Dec 2022 | Final holdout |

The final fold contains 297 prediction samples. It is intended to be evaluated only after model and feature choices are finalized. The code uses training-only feature scaling and a purging procedure to reduce leakage risk.

Neural network experiments use three random seeds (42, 123, 456), producing 270 training runs across six model configurations, three tasks, and five folds.

## Results

The following results come from the saved notebook outputs and the accompanying research paper.

### Final test: October 2021 – December 2022

| Model | Next-day direction accuracy (price only) | Next-day direction accuracy (+ news) | Volatility skill (price only) | Volatility skill (+ news) |
| --- | ---: | ---: | ---: | ---: |
| LSTM | 47.92% | 48.82% | 0.1479 | 0.1459 |
| Transformer | 48.60% | 46.80% | 0.1541 | 0.1588 |
| GRU | 48.48% | 48.26% | **0.1705** | 0.1656 |
| Linear models | 48.82% | 49.16% | 0.1901 | 0.1283 |

Linear models refer to logistic regression for direction and ridge regression for volatility. Neural network scores are averaged over three random seeds.

**How to read the results:** Direction accuracy is the percentage of correct up/down predictions. A volatility skill score of 0.1705 means the model reduced squared prediction error by 17.05% compared with predicting the recent 20-day average trading range. Higher values are better; zero means no improvement over that benchmark.

### Key findings

- **GRU is competitive:** It achieved the best final volatility score among the deep learning models. However, LSTM performed better on average during the four development folds (0.1517 versus GRU's 0.1406).
- **Direction is difficult to predict:** The best final next-day direction accuracy among deep learning models was 48.82% (LSTM + news), below the historical-direction benchmark of 50.51%.
- **Volatility is more predictable:** Price-only ridge regression achieved the highest final volatility skill score overall (0.1901), showing that more complex models are not always better.
- **News did not consistently help:** Adding sentiment reduced average next-day direction accuracy and volatility skill for all three neural architectures across the development folds.
- **Five-day direction:** The best final deep learning accuracy was 47.14% (Transformer + news), below the historical-direction benchmark of 57.24%. One LSTM probability-loss comparison favored news, but accuracy remained unchanged at 46.13%.

The notebook also reports AUC for classification and RMSE and MAE for volatility. A paired block-bootstrap analysis (2,000 resamples, 20-observation blocks, 95% confidence intervals) assesses differences in prediction loss between price-only and news-enhanced models.

## Generated outputs

Running the notebook creates these files in its working directory:

| File | Description |
| --- | --- |
| `AAPL_WF_predictions.pkl` | Cached predictions used to resume completed folds. |
| `AAPL_WF_Development_Per_Run.csv` | Detailed model and baseline metrics for development folds. |
| `AAPL_WF_FinalTest_Per_Run.csv` | Detailed final test metrics; generated when final testing is enabled. |

Plots, fold summaries, news-effect comparisons, and bootstrap confidence intervals are displayed inside the notebook. A full run may take several minutes or longer depending on hardware. If you change the data or model implementation, remove the old prediction cache before rerunning; its configuration check does not detect every possible change. Only load pickle files you trust.

## Limitations

- The study covers one stock and a specific historical period; results may not generalize to other companies or future markets.
- The news file contains dates but no exact publication times. Same-day news may have been published after the market closed. A one-day lag option is available for stricter testing.
- The purging rule allows the last five-day training label to reach the first test date. A stricter boundary would reduce this risk.
- The bootstrap comparisons test the effect of adding news, not whether GRU is statistically superior to other architectures. Multiple comparisons were not adjusted.
- The original news collection and FinBERT scoring pipeline are not included, and package versions are not pinned. Exact reproduction may vary with software versions, hardware, or changes to downloaded data.

## Future work

Possible extensions include bidirectional GRU (BiGRU), GRU with an attention mechanism, combining predictions from multiple architectures, testing additional stocks, and evaluating news with precise publication timestamps.

## Research paper and references

The accompanying course research paper, *DS340W Research Paper*, provides the full literature review and research discussion.

Related research:

1. [Series Decomposition Transformer with Period-Correlation for Stock Market Index Prediction](https://www.sciencedirect.com/science/article/abs/pii/S0957417423019267)
2. [Enhancing Stock Price Prediction Using GANs and Transformer-Based Attention Mechanisms](https://link.springer.com/article/10.1007/s00181-024-02644-6)
3. [CNN-Trans-SPP: A Small Transformer with CNN for Stock Price Prediction](https://www.aimspress.com/article/doi/10.3934/era.2024314?viewType=HTML)

Suggested citation: Idiculla, E., & Dsouza, R. (2026). *DS340W Research Paper*. The Pennsylvania State University.

## License and disclaimer

No software license was supplied with the project files. Confirm the authors' intended license and the data providers' redistribution terms before publishing the datasets or reusing the code. In particular, news headlines and relevant article text may be subject to third-party rights.

This project was developed for academic research and educational purposes. It is not a trading system or financial advice.
