import pandas as pd


def process_csv_file(file_name):

    df = pd.read_csv(file_name, sep=";")
    # print(df.columns)

    df = df[df["tag"] != "measure_training_energy"]
    # df['cpu_cons'] = df['core_0'] * 1e-6 
    df['gpu_cons'] = (df['nvidia_gpu_0'] + df['nvidia_gpu_1'] +df['nvidia_gpu_2'] +df['nvidia_gpu_3'])*1e-3

    # df['cpu_cons'] = df['core_0'] * (df['duration'] / 3600)
    # df['gpu_cons'] = df['nvidia_gpu_0'] * (df['duration'] / 3600)

    output_file_name = file_name.replace(".csv", "_processed.csv")
    df.to_csv(output_file_name, index=False)


def process_csv_cluster_file(file_name):

    df = pd.read_csv(file_name, sep=";")
    # print(df.columns)

    df['cpu_cons'] = (df['package_0'] + df["package_1"]) * 1e-6 
    # df['gpu_cons'] = df['nvidia_gpu_0'] * 1e-3 

    output_file_name = file_name.replace(".csv", "_processed.csv")
    df.to_csv(output_file_name, index=False)


process_csv_file("/home/ppc/projects/dawak/res31/result_cp.csv")
process_csv_file("/home/ppc/projects/dawak/res31/result_cp1.csv")
process_csv_file("/home/ppc/projects/dawak/res31/result_cp2.csv")
process_csv_file("/home/ppc/projects/dawak/res31/result_cp3.csv")
process_csv_file("/home/ppc/projects/dawak/res31/result_cp4.csv")
process_csv_file("/home/ppc/projects/dawak/res31/result_wiki.csv")
process_csv_file("/home/ppc/projects/dawak/res31/result_wiki1.csv")
process_csv_file("/home/ppc/projects/dawak/res31/result_wiki2.csv")
process_csv_file("/home/ppc/projects/dawak/res31/result_wiki3.csv")
process_csv_file("/home/ppc/projects/dawak/res31/result_wiki4.csv")
process_csv_file("/home/ppc/projects/dawak/res31/result_metr.csv")
process_csv_file("/home/ppc/projects/dawak/res31/result_metr2.csv")
process_csv_file("/home/ppc/projects/dawak/res31/result_metr3.csv")


process_csv_file("/home/ppc/projects/dawak/res23/result_cp.csv")
process_csv_file("/home/ppc/projects/dawak/res23/result_cp1.csv")
process_csv_file("/home/ppc/projects/dawak/res23/result_cp2.csv")
process_csv_file("/home/ppc/projects/dawak/res23/result_cp3.csv")
process_csv_file("/home/ppc/projects/dawak/res23/result_cp4.csv")
process_csv_file("/home/ppc/projects/dawak/res23/result_cp5.csv")
process_csv_file("/home/ppc/projects/dawak/res23/result_wiki.csv")
process_csv_file("/home/ppc/projects/dawak/res23/result_wiki1.csv")
process_csv_file("/home/ppc/projects/dawak/res23/result_wiki2.csv")
process_csv_file("/home/ppc/projects/dawak/res23/result_wiki3.csv")
process_csv_file("/home/ppc/projects/dawak/res23/result_wiki4.csv")
process_csv_file("/home/ppc/projects/dawak/res23/result_wiki5.csv")
process_csv_file("/home/ppc/projects/dawak/res23/result_metr.csv")
process_csv_file("/home/ppc/projects/dawak/res23/result_metr2.csv")
process_csv_file("/home/ppc/projects/dawak/res23/result_metr3.csv")

process_csv_cluster_file("./res23/result_cp_clustering10.csv")
process_csv_cluster_file("./res23/result_cp_clustering18.csv")
process_csv_cluster_file("./res23/result_cp_clustering20.csv")
process_csv_cluster_file("./res23/result_wiki_clustering10.csv")
process_csv_cluster_file("./res23/result_wiki_clustering18.csv")
process_csv_cluster_file("./res23/result_wiki_clustering20.csv")
process_csv_cluster_file("./res23/result_metr_clustering10.csv")
process_csv_cluster_file("./res23/result_metr_clustering18.csv")
process_csv_cluster_file("./res23/result_metr_clustering20.csv")


process_csv_cluster_file("./res31/result_cp_clustering10.csv")
process_csv_cluster_file("./res31/result_cp_clustering18.csv")
process_csv_cluster_file("./res31/result_cp_clustering20.csv")
process_csv_cluster_file("./res31/result_wiki_clustering10.csv")
process_csv_cluster_file("./res31/result_wiki_clustering18.csv")
process_csv_cluster_file("./res31/result_wiki_clustering20.csv")
process_csv_cluster_file("./res31/result_metr_clustering10.csv")
process_csv_cluster_file("./res31/result_metr_clustering18.csv")
process_csv_cluster_file("./res31/result_metr_clustering20.csv")