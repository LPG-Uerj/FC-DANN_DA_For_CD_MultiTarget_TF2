import argparse
import shutil
import os
import SharedParameters

baseline_paths = [
    'results_tr_Cerrado_MA_classification_S_Cerrado_MA_T_Cerrado_MA',
    'results_tr_Cerrado_MA_classification_uncertainty__S_Cerrado_MA_T_Cerrado_MA',
    
    'results_tr_Amazon_PA_classification_S_Amazon_PA_T_Amazon_PA',
    'results_tr_Amazon_PA_classification_uncertainty__S_Amazon_PA_T_Amazon_PA',
    
    'results_tr_Amazon_RO_classification_S_Amazon_RO_T_Amazon_RO',
    'results_tr_Amazon_RO_classification_uncertainty__S_Amazon_RO_T_Amazon_RO',
]


for res in baseline_paths:
    result_file = os.path.join(SharedParameters.RESULTS_MAIN_PATH,res,"Results.txt")
    destination = os.path.join(SharedParameters.RESULTS_MAIN_PATH, f"{res}.txt")
    
    if not os.path.exists(result_file):
        print(f"Result file {result_file} does not exist. Skipping.")
        continue
    
    print(f"Copying from {result_file} to {destination}")
    
    shutil.copy(result_file, destination)