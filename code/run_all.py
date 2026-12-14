"""Run the whole workflow in order, from the raw Hugging Face files to every output.

Each step reads only what the steps before it wrote:
  01_clean_data.py        data/raw/*.parquet            -> data/clean/
  02_eda.py               data/clean/                   -> output/02_eda/
  03_compare_models.py    data/clean/ (training rows)   -> output/03_compare_models/
  03b_tune_text_models.py data/clean/ (training rows)   -> output/03_compare_models/tuning_grid.csv
  03c_logit_explain.py    data/clean/ (training rows)   -> output/03_compare_models/logit_*
  04_verify_model.py      data/clean/ (all rows)        -> models/, output/04_verify_model/
  05_product_types.py     data/clean/                   -> output/05_further_analysis/
  06_product_signal.py    data/clean/                   -> output/06_product_signal/
  07_learning_curve.py    data/clean/                   -> output/07_learning_curve/
Run from the repository root:  python code/run_all.py   (about 2 minutes)
"""
import subprocess, sys, time
STEPS = ['01_clean_data.py', '02_eda.py', '03_compare_models.py', '03b_tune_text_models.py',
         '03c_logit_explain.py', '04_verify_model.py', '05_product_types.py', '06_product_signal.py', '07_learning_curve.py']
for s in STEPS:
    t = time.time(); print(f'--- running code/{s}', flush=True)
    subprocess.run([sys.executable, f'code/{s}'], check=True, stdout=subprocess.DEVNULL)
    print(f'    done in {time.time() - t:.0f}s', flush=True)
print('All steps finished.')
