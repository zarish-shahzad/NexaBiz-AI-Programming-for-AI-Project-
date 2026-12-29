# 🛍️ NexaBiz AI

> 🤖 A modular AI assistant that helps small shops clean their data, forecast sales, understand customers, plan deliveries and create offers.

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?logo=streamlit&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-From_Scratch_AI-013243?logo=numpy&logoColor=white)

![NexaBiz AI overview dashboard](assets/dashboard.png)

*📸 Overview tab, using the TechNova Electronics sample data.*

---

## 😟 The Problem

| Problem | What happens |
|---|---|
| 🧾 Messy records | Mixed date formats, duplicates, misspelled city names |
| 📦 Stock guesswork | Overstock, or missed seasonal demand |
| 👥 Lost customers | Nobody notices who stopped coming |
| ⛽ Wasted trips | Delivery order is decided from memory |

💭 Shop owners need **answers and actions**, not only spreadsheets.

---

## 🧩 Features

| Module | What it does | Method |
|---|---|---|
| 🧹 Data Cleaner | Turns messy CSV/Excel into a clean table and report | Pandas |
| 📈 Sales Forecaster | Predicts the coming months with a likely range | Linear regression |
| 👥 Customer Segmenter | Groups customers by buying behaviour | RFM + K-means++ |
| 💬 Sentiment Analyzer | Reads English and Roman Urdu reviews | Naive Bayes |
| 🚚 Route Optimizer | Plans shorter delivery trips | A* + greedy + 2-opt |
| 💡 Business Advisor | Gives advice with reasons | Forward chaining |
| 📣 Marketing Tools | Creates offer messages, cards and QR codes | Templates |

📊 A dashboard shows the charts and lets you download the results.

🧠 The regression, K-means, Naive Bayes and A* algorithms are **written from scratch**. No paid AI API is used.

---

## 🔄 How Data Flows

```mermaid
flowchart LR
    A[📄 CSV / Excel] --> B[🧹 Data Cleaner]
    B --> C[📈 Forecaster]
    B --> D[👥 Segmenter]
    B --> E[💬 Sentiment]
    B --> F[🚚 Route]
    C --> G[💡 Advisor]
    D --> G
    E --> G
    F --> G
    G --> H[📣 Offers]
```

---

## 🏗️ Architecture

Every module inherits from one abstract `BaseModule`. `NexabizPipeline` runs the modules in order and passes a shared `context` dictionary between them. A failing module reports its error without crashing the app.

```mermaid
classDiagram
    BaseModule <|-- DataCleaner
    BaseModule <|-- SalesForecaster
    BaseModule <|-- CustomerSegmenter
    BaseModule <|-- SentimentAnalyzer
    BaseModule <|-- RouteOptimizer
    BaseModule <|-- BusinessAdvisor
    BaseModule <|-- MarketingTools
    NexabizPipeline o-- BaseModule
    class BaseModule {
        <<abstract>>
        +check_inputs(ctx)
        +run(ctx)
        +safe_run(ctx)
    }
    class NexabizPipeline {
        +register(module)
        +run(raw_df, config)
    }
```

---

## 🚀 Getting Started

### 1️⃣ Install

```bash
pip install streamlit pandas numpy matplotlib openpyxl qrcode scikit-learn
```

ℹ️ `scikit-learn` and `qrcode` are optional. `openpyxl` is needed for Excel files.

### 2️⃣ Run

```bash
python -m streamlit run nexabiz_ai.py    # 🌐 web app
python nexabiz_ai.py --demo              # 💻 terminal demo
python nexabiz_ai.py --selftest          # 🧪 correctness checks
```

### 3️⃣ Use

1. 📂 Choose the built-in sample shop or upload your own file.
2. ⚙️ Set the shop name, city, customer groups and forecast months.
3. ▶️ Press **Analyse my shop**.

### 📱 Optional: QR code offer cards

To let a phone open an offer card by scanning its QR code, create `.streamlit/config.toml` in the project folder, then restart the app:

```toml
[server]
enableStaticServing = true
```

The phone must be on the same Wi-Fi network as the computer.

---

## 📋 Input File Format

| Column | Required |
|---|---|
| `date` | ✅ |
| `customer_id` | ✅ |
| `product` | ✅ |
| `quantity` | ✅ |
| `unit_price` | ✅ |
| `city` | Optional (needed for delivery routes) |
| `category` | Optional |
| `review` | Optional (needed for sentiment results) |

📅 Sales forecasting needs at least 8 months of data.

---

## ✅ Results

### 📊 Forecast accuracy (240-customer sample)

```mermaid
xychart-beta
    title "Forecast accuracy (%)"
    x-axis ["3-month avg", "6-month trend", "Long-term trend", "Trend + season"]
    y-axis "Accuracy (%)" 0 --> 100
    bar [64.2, 54.8, 64.1, 71.9]
```

| Test | Result |
|---|---|
| 🧪 Self-tests | All passed |
| 💬 Review accuracy | 96.7% on generated test phrases |
| 🚚 5-city route | 2-opt matched the brute-force best |
| ⚡ Speed | 5,059 rows analysed in about 0.4 s |

⚠️ Real customer reviews may score lower than the generated test phrases.

---

## 🔮 Limitations and Future Work

| Today | Next |
|---|---|
| Sentiment trained on generated phrases | 🗣️ Train on real reviews |
| Approximate road distances | 🛰️ Live map distances |
| No saved database | 🗄️ Database and logins |
| Forecasts for total monthly sales | 📦 Per-product forecasts |

---

## 👩‍💻 Team

- **Zarish Shahzad**
- **Mehral Qureshi**
- **Noor Ul Eman**
