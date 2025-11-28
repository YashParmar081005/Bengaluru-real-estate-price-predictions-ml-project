# 🏙️ Bangalore Estates | AI Property Valuation

[![Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://streamlit.io)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/ML-Scikit--Learn-orange)](https://scikit-learn.org/)

A modern, animated machine learning web application that predicts real estate prices in Bangalore, India. Built with **Streamlit**, this app features a high-contrast "Dark Mode" UI, smooth CSS animations, and instant valuation estimates.

## ✨ Key Features

* **🔮 Accurate Predictions:** Uses a pre-trained Machine Learning model (Linear Regression) to estimate property values based on historical data.
* **🎨 Modern Dark UI:** Features a custom CSS design with:
    * Animated gradient backgrounds.
    * Glassmorphism effects on result cards.
    * "Hero" section entrance animations.
    * Hover physics on buttons and metrics.
* **⚡ Real-time Calculation:** Instant price estimation based on:
    * Location (Micro-market)
    * Total Square Footage
    * Number of Bathrooms
    * BHK (Bedrooms)
* **📱 Responsive Design:** Optimized for both desktop and mobile viewing.

## 📂 Project Structure

```bash
├── app.py                            # Main Streamlit application
├── banglore_home_prices_model.pickle # Trained ML Model (Required)
├── columns.json                      # Column names for One-Hot Encoding (Required)
├── requirements.txt                  # Python dependencies
└── README.md                         # Documentation



