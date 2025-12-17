import Charts
import argparse
from Amazonia_Legal_RO import AMAZON_RO
from Amazonia_Legal_PA import AMAZON_PA
from Cerrado_Biome_MA import CERRADO_MA
import SharedParameters

parser = argparse.ArgumentParser()

parser.add_argument('--mapchart', dest='mapchart', type=eval, choices=[True, False], default=True)
parser.add_argument('--f1chart', dest='f1chart', type=eval, choices=[True, False], default=True)

args = parser.parse_args()
num_samples = 100

baseline_paths = [
    'results_tr_Amazon_PA_classification_S_Amazon_PA_T_Amazon_PA/',
    'results_tr_Amazon_PA_classification_uncertainty__S_Amazon_PA_T_Amazon_PA/',
]

baseline_checkpoints = [
    'checkpoint_tr_Amazon_PA_classification_Amazon_PA/',
    'checkpoint_tr_Amazon_PA_classification_uncertainty_Amazon_PA/',
]

baseline_labels = [
    SharedParameters.formatted_upper_bound_source_only_label("PA"),
    SharedParameters.formatted_upper_bound_source_only_label_uncertainty("PA")
]

args.checkpoint_results_main_path = "./results/"

target = AMAZON_PA.DATASET

titles = SharedParameters.formatted_chart_title("PA","PA")+'\n'
map_file = f'{SharedParameters.UNCERTAINTY_FILE_TITLE}_Ts_PA_Eval_PA'
metrics_file = f'Metrics_{SharedParameters.UNCERTAINTY_FILE_TITLE}_Ts_PA_Eval_PA'

Charts.create_all_charts(args, baseline_paths,baseline_labels,baseline_checkpoints,titles, map_file,metrics_file,num_samples,target)