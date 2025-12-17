import Charts
import argparse
from Cerrado_Biome_MA import CERRADO_MA
import SharedParameters

parser = argparse.ArgumentParser()

parser.add_argument('--mapchart', dest='mapchart', type=eval, choices=[True, False], default=True)
parser.add_argument('--f1chart', dest='f1chart', type=eval, choices=[True, False], default=True)

args = parser.parse_args()
num_samples = 100

baseline_paths = [
    'results_tr_Cerrado_MA_classification_S_Cerrado_MA_T_Cerrado_MA/',
    'results_tr_Cerrado_MA_classification_uncertainty__S_Cerrado_MA_T_Cerrado_MA/',
]

baseline_checkpoints = [
    'checkpoint_tr_Cerrado_MA_classification_Cerrado_MA/',
    'checkpoint_tr_Cerrado_MA_classification_uncertainty_Cerrado_MA/',
]

baseline_labels = [
    SharedParameters.formatted_upper_bound_source_only_label("MA"),
    SharedParameters.formatted_upper_bound_source_only_label_uncertainty("MA")
]

args.checkpoint_results_main_path = "./results/"

target = CERRADO_MA.DATASET

titles = SharedParameters.formatted_chart_title("MA","MA")+'\n'
map_file = f'{SharedParameters.UNCERTAINTY_FILE_TITLE}_Ts_MA_Eval_MA'
metrics_file = f'Metrics_{SharedParameters.UNCERTAINTY_FILE_TITLE}_Ts_MA_Eval_MA'

Charts.create_all_charts(args, baseline_paths,baseline_labels,baseline_checkpoints,titles, map_file,metrics_file,num_samples,target)