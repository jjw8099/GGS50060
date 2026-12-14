Results of the KISTI Neuron runs used in the report (NVIDIA A100, code/train_lcz.py, same model and settings as this notebook).
Folder names: <setting>_s<seed>; 'snone' = trained without a fixed seed.
Each run: pred_test.npy (predicted class 0-16 for each of the 24188 So2Sat test patches, from the saved probabilities) and metrics_test.json (computed with lcz_metrics of the notebook).
base_snone/newcity/: Exp. 1 predicted classes ({city}_pred.npy) for the 17 new cities by the base_snone model.
measure/act_slope_grad.csv: Exp. 2 per-layer mean activation slope (512 test patches) and mean |dL/dw| (last 5 epochs of tracking runs).
