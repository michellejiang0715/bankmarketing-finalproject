# bankmarketing-finalproject

# Introduction

We wanted to find out which customer and campaign characteristics are associated with a customer subscribing to a term deposit, and how well we could predict that outcome before a recorded marketing call. Previous campaign outcome showed the clearest pattern in our analysis. The pretrained TabICL model had the highest average precision on our test split, although it still missed most subscribers at the default cutoff.


## Data

We use the 4,521-row sample from the [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing). The target is `y` (yes/no). We keep `unknown` as a category, account for previous contact and use only information available before the recorded call. We exclude call duration to avoid data leakage. We use a stratified 80/20 train/test split with seed 42 and conduct EDA on the training data. The sample represents about 10% of the full bank-full.csv file. We chose it so the Hugging Face comparison would be practical on a laptop. UCI Bank Marketing dataset

The training and test sets had 3,616 and 905 rows, with a subscription rate of about 11.5% in each. The sample contained no exact duplicate rows. Some columns had an explicit unknown category which we kept. We excluded call duration because it only becomes available after the recorded call. We assumed the bank knows the planned call date and channel and then we converted the campaign contact count into the number of earlier attempts and recorded whether the customer had been contacted in a previous campaign separately from the number of days since that contact.

## Models and Methods
In the EDA notebook, we compared subscription rates and group sizes for categorical variables. For numeric variables, we measured point biserial correlation with the yes/no outcome and looked at subscription rates across balance quartiles. We used only the training rows for these comparisons.

We used a stratified 80/20 split with a fixed random seed. We compared a majority class baseline, logistic regression, random forest, and TabICL v2 on the same holdout. Logistic regression and random forest used training fitted one hot encoding and numeric scaling. TabICL used the Hugging Face checkpoint and took the labeled training rows as context for predicting the test rows. We used one TabICL ensemble member and fixed settings across all models. Our main metric was average precision (AP). We also reported ROC AUC and the recall at a 0.50 cutoff. We shuffled one test feature at a time to see which inputs the fitted random forest relied on most.

## Files

- `01_eda.ipynb`: data quality, subscription rates and associations between features and the target.
- `02_modeling.ipynb`: model training, evaluation, feature importance and outreach analysis.
- `bank_data.py`: shared data loading, feature preparation and train/test split.
- `data/bank.csv`: dataset.
- `requirements.txt`: Python packages needed to run the project.

## Results

We compare a majority baseline, logistic regression, random forest and pretrained TabICL v2. We use average precision (AP) as our main metric because most customers did not subscribe. We also report ROC-AUC, accuracy, precision and recall.

| Model | Test AP |
|---|---:|
| TabICL v2 | 0.392 |
| Random forest | 0.370 |
| Logistic regression | 0.329 |
| Majority baseline | 0.115 |

TabICL had the highest AP, but at the 0.50 cutoff it found only 21 of 104 subscribers. We also compare different cutoffs and look at how many subscribers the bank could identify by contacting the highest-ranked customers. Run the additional modeling cells to see these results.

## Conclusions and Next Stops
Previous campaign outcome was the clearest finding. TabICL gave the strongest ranking in our experiment and its low recall at 0.50 makes the choice of cutoff important. The next steps would be to test on a later period using the full dataset and choose a cutoff on validation data based on how many customers the bank can contact. We should also look at results across customer groups before using the scores to plan outreach. The current sample comes from one bank's historical campaigns and it includes people the bank already chose to contact. This limits what we can conclude about other customers and future campaigns.



## How to run

From the project folder, install the packages and open Jupyter:

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

Run `01_eda.ipynb` and then `02_modeling.ipynb` from top to bottom. TabICL downloads its pretrained checkpoint from Hugging Face on the first run. If the checkpoint is already downloaded, set `TABICL_CHECKPOINT` to its local path. The model can run on a CPU or use CUDA when available. Package versions are not pinned because the original environment versions were not recorded.

## Limitations

We use historical data and one train/test split. We would test on a later campaign to see whether the results hold up and use separate validation data to choose a cutoff. We would also consider calling costs, subscription value, calibration and fairness before using the model in practice.
