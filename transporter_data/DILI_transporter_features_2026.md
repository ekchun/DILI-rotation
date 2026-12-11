# DILI transporter features for predicting on DILIst_smiles

Here is the notebook I used to merge the predicted values with true values (after adding more real transporter validation data from Giacomini DR experiments on a few compounds): `~/workspace/DILI_Notebooks/DILIst_txptr_add_valid_featurize_and_predict_txptr_on_DILIst_AMPL120.ipynb`

The models were trained with AMPL 1.2.0 so they probably need to be retrained/updated. The dataset used was `workspace/datasets/2021_DILI_transporters_datasets/transporters_pIC50_add_valid.csv`

In this notebook I merged real values from 3 transporter datasets:

```
txptr=pd.read_csv("/g/g16/apaulson/workspace/datasets/transporters_pIC50_add_valid.csv", index_col=0)
```

into DILIst_smiles:
```
dilist=pd.read_csv("/g/g16/apaulson/workspace/datasets/DILIst_smiles.csv", index_col=0)
```

And then I ran predictions on an ensemble of transporter models for each dataset (7 models for MRP3, 13 models for MRP4 and 8 models for BSEP):
```
mrp3=pd.read_csv("~/workspace/DILI_Notebooks/20220115_AMPL120_active_MRP3_tcpl_adj_add_valid_top_models.csv", index_col=0)
mrp4=pd.read_csv("~/workspace/DILI_Notebooks/20220115_AMPL120_active_MRP4_tcpl_adj_add_valid_top_models.csv", index_col=0)
bsep=pd.read_csv("~/workspace/DILI_Notebooks/20211014_AMPL120_active_BSEP_tcpl_adj_top_models.csv", index_col=0)
```

To create final predictions, I used a thresholding method:
1. sum all the active vs inactive predictions
2. if 3/7 or more MRP3 models voted active, I counted it as active.
3. if 5/13 or more MRP4 models voted active, I counted it as active.
4. if 6/8 or more BSEP models voted active, I counted it as active.
```
# choose 3
df['MRP3_vote'] =  [0 if val <3 else 1 for val in df.MRP3_pred_any]
print(df.MRP3_vote.sum())
df['MRP4_vote'] =  [0 if val <5 else 1 for val in df.MRP4_pred_any]
print(df.MRP4_vote.sum())
df['BSEP_vote'] =  [0 if val <6 else 1 for val in df.BSEP_pred_any]
print(df.BSEP_vote.sum())
```
These thresholds were selected from `~/workspace/DILI_Notebooks/DILI_txptr_add_valid_04_featurize_and_predict.ipynb`:
Looking at the combined votes from all selected models, examine the combined metrics and select a threshold of votes needed to maximize (bal_acc) metric. 
** I think maybe I cheated and selected based on how the ensemble performed on the test set. This should be redone.


Lastly, I backfilled the missing (0/1) classifications for each transporter with the ensemble predictions. 
