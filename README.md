# Predicting Used Car Prices: Machine Learning in R

## Overview
This project builds a predictive machine learning model to estimate the fair market value of used cars. By analyzing physical characteristics and history, the model helps identify overpriced and underpriced vehicles for sale, while assisting sellers in listing their vehicles at a fair price. 

*Note: This was a collaborative academic project. See the "My Contribution" section below for my specific role.*

## Tools & Libraries Used
* **Language:** R
* **Machine Learning:** `caret`, `randomForest`, `leaps` (Stepwise Regression)
* **Data Manipulation & Visualization:** `dplyr`, `ggplot2`, `gridExtra`

## My Contribution
As the **Project Lead** for this group analysis, my specific technical contributions included:
* **Model Engineering:** Designed and implemented all three machine learning models (Multiple Linear Regression, Backward Stepwise Regression, and Random Forest).
* **Validation:** Programmed the 10-fold Cross-Validation architecture using the `caret` package to ensure robust, non-overfitted performance estimates.
* **Evaluation:** Conducted the final comparative analysis of the models, interpreting RMSE and R-Squared metrics to determine the optimal production model.

## Data Engineering & Preprocessing
The dataset utilized contains 2,498 observations sourced from auctionexport.com. To prepare the data for modeling, several transformations were applied:
1. **Feature Engineering:** Converted the manufacturing `year` into a `car_age` variable to better capture linear depreciation.
2. **Addressing Multicollinearity:** Removed the `brand` variable, retaining the more specific `model` variable (e.g., "Civic" inherently implies "Honda").
3. **Noise Reduction:** Grouped rare categories (models, colors, and states with fewer than 20 listings) into an "Other" category to stabilize coefficient estimates and prevent overfitting.

## Exploratory Data Analysis (EDA)
![Price Distribution](images/price_distribution.png)
* **Finding:** The distribution of car prices is heavily right-skewed, with most vehicles falling between $5k and $30k. 
* **Impact:** This skewness means a few highly expensive cars can heavily influence the Root Mean Square Error (RMSE) during modeling.

## Machine Learning Models
The data was split into an 80% training / 20% testing set. We utilized **10-Fold Cross-Validation** on the training set to evaluate three different models:

1. **Multiple Linear Regression (Baseline):** Assumes a linear relationship between characteristics and price.
2. **Backward Stepwise Regression:** Automatically removes the least helpful variables to simplify the model.
3. **Random Forest:** An ensemble method using 100 decision trees with bootstrap sampling, capable of capturing complex, non-linear relationships.

## Results & Final Approach
![Model Performance](images/model_performance.png)

| Model | 10-Fold CV RMSE | Test RMSE | Test R² |
| :--- | :--- | :--- | :--- |
| **Model 1: Multiple Linear Regression** | 8,096 | 7,654 | 0.562 |
| **Model 2: Backward Stepwise (nvmax=4)** | 10,082 | 9,419 | 0.344 |
| **Model 3: Random Forest (mtry=32)** | **7,504** | **6,606** | **0.676** |

The **Random Forest** model significantly outperformed the linear models, achieving the lowest Test RMSE ($6,606) and the highest R-Squared (67.6%). 

**Conclusion:** Car prices do not follow strict linear depreciation; they are dependent on complex interactions between multiple variables. The Random Forest model successfully captured these nuances, making it the most reliable tool for estimating vehicle value.

## Limitations
Because the data was sourced exclusively from auctionexport.com, it introduces a sampling bias. Auction vehicles may differ systematically from standard dealer inventory or private sales (e.g., higher mileage, distressed sales). Therefore, predictions may not generalize perfectly to the broader, non-auction used car market.