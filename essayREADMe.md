# Predicting term deposit subscriptions

## Introduction

We wanted to find out which customer and campaign characteristics are associated with a customer subscribing to a term deposit, and how well we could predict that outcome before a recorded marketing call. Previous campaign outcome showed the clearest pattern in our analysis. The pretrained TabICL model had the highest average precision on our test split, although it still missed most subscribers at the default cutoff.

## Data description

We used the official UCI `bank.csv` sample, which contains 4,521 records and 16 original predictors from historical phone marketing campaigns at a Portuguese bank. The target, `y`, is yes if the customer subscribed to a term deposit and no otherwise. The predictors cover customer information such as age, occupation, balance and loans, as well as details about current and previous campaigns. The sample represents about 10% of the full `bank-full.csv` file. We chose it so the Hugging Face comparison would be practical on a laptop. [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank%2Bmarketing)

The training and test sets had 3,616 and 905 rows, with a subscription rate of about 11.5% in each. The sample contained no exact duplicate rows. Some columns had an explicit `unknown` category, which we kept. We excluded call duration because it only becomes available after the recorded call. We assumed the bank knows the planned call date and channel, converted the campaign contact count into the number of earlier attempts, and recorded whether the customer had been contacted in a previous campaign separately from the number of days since that contact.

## Models and methods

In the EDA notebook, we compared subscription rates and group sizes for categorical variables. For numeric variables, we measured point-biserial correlation with the yes/no outcome and looked at subscription rates across balance quartiles. We used only the training rows for these comparisons.

We used a stratified 80/20 split with a fixed random seed. We compared a majority-class baseline, logistic regression, random forest, and TabICL v2 on the same holdout. Logistic regression and random forest used training-fitted one-hot encoding and numeric scaling. TabICL used the Hugging Face checkpoint and took the labeled training rows as context for predicting the test rows. We used one TabICL ensemble member and fixed settings across all models. The course sections on logistic regression, validation, and ensembles informed the comparison. [Course syllabus](https://jfkoehler.github.io/bootcamp_fa_26/syllabus.html) · [TabICL v2 checkpoint](https://huggingface.co/jingang/TabICL/blob/main/tabicl-classifier-v2-20260212.ckpt)

Our main metric was average precision (AP), which summarizes the tradeoff between finding subscribers and avoiding false positives across score thresholds. We also reported ROC AUC and the accuracy, precision, and recall at a 0.50 cutoff. Finally, we shuffled one test feature at a time to see which inputs the fitted random forest relied on most.

## Results and interpretation

Among customers with a recorded successful previous campaign, 65.7% subscribed in the current campaign (65 of 99), compared with 12.9% after a previous failure (52 of 404). The subscription rate was 15.6% without a housing loan and 8.5% with one. Previous campaign outcome was also the random forest's most important input by permutation, followed by contact month. Some months had few records, and the patterns could reflect when the bank chose whom to call. These are associations in historical data. They cannot establish that changing a feature would increase subscriptions.

The numeric variables had weak linear associations. For example, the correlation for average balance was 0.025, although the subscription rate was 8.4% in the lowest balance quartile and 15.2% in the highest. Looking at both numbers helps show how a weak overall linear relationship can still go along with differences across groups.

| Model | Average precision | ROC AUC | Accuracy | Precision at 0.50 | Recall at 0.50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TabICL v2 (Hugging Face) | 0.392 | 0.766 | 0.890 | 0.553 | 0.202 |
| Random forest | 0.370 | 0.752 | 0.894 | 0.700 | 0.135 |
| Logistic regression | 0.329 | 0.737 | 0.886 | 0.516 | 0.154 |
| Majority baseline | 0.115 | 0.500 | 0.885 | 0.000 | 0.000 |

TabICL ranked likely subscribers best by average precision on this split. At the 0.50 cutoff, it identified 21 of 104 actual subscribers and missed 83. The majority baseline reached 88.5% accuracy while finding zero subscribers, which shows why we used AP to compare the models. TabICL's AP advantage over random forest was 0.022 on one split, so we would check whether it holds across other splits before choosing a model.

## Conclusion and next steps

Previous campaign outcome was the clearest finding. TabICL gave the strongest ranking in our experiment, and its low recall at 0.50 makes the choice of cutoff important. Next, we would test on a later period using the full dataset and choose a cutoff on validation data based on how many customers the bank can contact. We would also look at results across customer groups before using the scores to plan outreach. The current sample comes from one bank's historical campaigns and includes people the bank already chose to contact, which limits what we can conclude about other customers and future campaigns.

## Run the project

From this repository's root, create a virtual environment and run:

```bash
python -m pip install -r requirements.txt
python -m jupyter lab
```

Run [01_eda.ipynb](01_eda.ipynb), then [02_modeling.ipynb](02_modeling.ipynb). Both notebooks include saved outputs. The modeling notebook downloads the public TabICL checkpoint on its first run and uses CUDA when available. If the checkpoint is already downloaded, set `TABICL_CHECKPOINT` to its local path before launching Jupyter.

For the presentation, the previous campaign outcome chart shows the main EDA finding. The precision-recall plot and confusion matrix explain why a model can rank customers reasonably well and still miss many subscribers at a 0.50 cutoff.

## Data attribution

Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Data set]. UCI Machine Learning Repository. This repository includes the unchanged `bank.csv` sample under CC BY 4.0. [Dataset DOI](https://doi.org/10.24432/C5K306) · [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/) · [Original study for this data variant](https://hdl.handle.net/1822/14838)
