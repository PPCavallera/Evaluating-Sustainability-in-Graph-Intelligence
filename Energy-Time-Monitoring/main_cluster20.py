from training.clusering_process import clusering_process
from datasets_preparation.get_data_wiki_dcrnn import get_raw_data as get_raw_data_wiki
from datasets_preparation.get_data_metr_dcrnn import get_raw_data as get_raw_data_metr
from datasets_preparation.get_data_windmill_dcrnn import get_raw_data as get_raw_data_windmill
from datasets_preparation.get_data_cp_dcrnn import get_raw_data as get_raw_data_cp

df_wiki, A_wiki = get_raw_data_wiki()
df_metr, A_metr = get_raw_data_metr()
df_windmill, A_windmill = get_raw_data_windmill()
df_cp, A_cp = get_raw_data_cp()
print("wiki")
for _ in range(100):
    clusering_process(df_wiki, A_wiki, 12, 'result_wiki_clustering20.csv')
print("metr")
for _ in range(100):
    clusering_process(df_metr, A_metr, 8, 'result_metr_clustering20.csv')
print("windmill")
for _ in range(100):
    clusering_process(
        df_windmill,
        A_windmill,
        8,
        'result_windmill_clustering20.csv')
print("cp")
for _ in range(100):
    clusering_process(df_cp, A_cp, 4, 'result_cp_clustering20.csv')
