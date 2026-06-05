import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


freq = [300,
        480,
        660,
        840,
        1020,
        1200,
        1380,
        1560,
        1740,
        1920, 
        2100]

def create_figures(file_name, x_list, device):
    df = pd.read_csv(file_name)

    for tag in df['tag'].unique():
        fig, ax1 = plt.subplots(figsize=(12, 6))
        color = 'tab:red'
        
        # Increased fontsize for X and Y axis labels
        ax1.set_xlabel('Frequency (MHz)', fontsize=14)
        ax1.set_ylabel('Duration (s)', fontsize=14)
        
        ax1.plot(x_list, df[df["tag"] == tag]["duration"],
                label="Execution time", color=color)
        
        # Added labelsize to increase the numbers on the axis
        ax1.tick_params(axis='y', labelcolor=color, labelsize=12)
        ax1.tick_params(axis='x', labelsize=12)

        ax2 = ax1.twinx()  # instantiate a second Axes that shares the same x-axis

        color = 'tab:blue'
        # we already handled the x-label with ax1
        
        # Increased fontsize for the second Y axis label
        ax2.set_ylabel('Consumption (J)', fontsize=14)
        
        # ax2.plot(freq, df[df["tag"] == tag]["cpu_cons"], label="CPU Consumption", color='green', linestyle=':', linewidth=2)
        ax2.plot(x_list,
                df[df["tag"] == tag]["gpu_cons"],
                label='GPU Consumption' if device == "gpu_cons" else 'CPU Consumption',
                color='blue',
                linestyle='--',
                linewidth=2)
        
        # Added labelsize here as well
        ax2.tick_params(axis='y', labelcolor=color, labelsize=12)

        # ax1.set_title('CP - Model comparison for node ' , fontsize=14)
        # ax1.set_xlabel('X', fontsize=12)
        # ax1.set_ylabel('Value', fontsize=12)
        ax1.grid(True, linestyle='--', alpha=0.5)
        
        # Increased legend fontsize from 10 to 12
        ax1.legend(loc='upper left', fontsize=12)
        ax2.legend(loc='lower left', fontsize=12)
        # plt.tight_layout()
        output_file_name = file_name.replace("_processed.csv", tag+".png")

        plt.savefig(output_file_name)


def create_figures_tradeoff(file_name, x_list, device):
        df = pd.read_csv(file_name)

        # df['Tnorm'] = (df['duration'] - df['duration'].min()) / \
        # (df['duration'].max() - df['duration'].min())
        # df['Cons_gpu_norm'] = (df['gpu_cons'] - df['gpu_cons'].min()) / \
        # (df['gpu_cons'].max() - df['gpu_cons'].min())
        # df['Cons_cpu_norm'] = (df['cpu_cons'] - df['cpu_cons'].min()) / \
        # (df['cpu_cons'].max() - df['cpu_cons'].min())
        # df['TO'] = 0.5 * df['Tnorm'] + 0.5 * (df['Cons_gpu_norm'] if device == "gpu_cons" else df['Cons_cpu_norm'])
        # df.to_csv(file_name)

        for tag in df['tag'].unique():
                fig, ax1 = plt.subplots(figsize=(12, 6))
                current_df = df[df["tag"] == tag].copy()
                current_df['Tnorm'] = (current_df['duration'] - current_df['duration'].min()) / \
                (current_df['duration'].max() - current_df['duration'].min())
                current_df['Cons_gpu_norm'] = (current_df['gpu_cons'] - current_df['gpu_cons'].min()) / \
                (current_df['gpu_cons'].max() - current_df['gpu_cons'].min())
                current_df['Cons_cpu_norm'] = (current_df['cpu_cons'] - current_df['cpu_cons'].min()) / \
                (current_df['cpu_cons'].max() - current_df['cpu_cons'].min())
                current_df['TO'] = 0.5 * current_df['Tnorm'] + 0.5 * (current_df['Cons_gpu_norm'] if device == "gpu_cons" else current_df['Cons_cpu_norm'])
                color = 'tab:red'
                ax1.set_xlabel('Frequency (MHz)')
                ax1.set_ylabel('Trade-off')
                ax1.plot(x_list, current_df["TO"],
                        label="Trade-off curve for (0.5; 0.5)", color=color)
                ax1.tick_params(axis='y', labelcolor=color)

                # ax1.set_title('CP - Model comparison for node ' , fontsize=14)
                # ax1.set_xlabel('X', fontsize=12)
                # ax1.set_ylabel('Value', fontsize=12)
                ax1.grid(True, linestyle='--', alpha=0.5)
                ax1.legend(loc='upper left', fontsize=10)
                # ax2.legend(loc='lower left', fontsize=10)
                output_file_name = file_name.replace("_processed.csv", tag+"_tradeoff.png")
                plt.savefig(output_file_name)

                
# create_figures("nancy/result_cp_processed.csv", freq, "gpu_cons")
# create_figures("nancy/result_wiki_processed.csv", freq, "gpu_cons")
# create_figures("sophia/result_cp_processed.csv", freq, "gpu_cons")
# create_figures("sophia/result_wiki_processed.csv", freq, "gpu_cons")# create_figures("results/result__processed.csv", freq, "gpu_cons")

def display_cluster_consumption(file_name, x_list):
        df = pd.read_csv(file_name)
        for tag in df['tag'].unique():

                current_df = df[df['tag'] == tag]

                current_df = current_df[["duration","cpu_cons"]]
                current_df = current_df.groupby(np.arange(len(current_df)) // 100).mean()
                fig, ax1 = plt.subplots(figsize=(12, 6))
                color = 'tab:red'
                ax1.set_xlabel('CPU Threads')
                ax1.set_ylabel('Duration (s)')
                ax1.plot(x_list, current_df["duration"],
                        label="Execution time", color=color)
                ax1.tick_params(axis='y', labelcolor=color)

                ax2 = ax1.twinx()  # instantiate a second Axes that shares the same x-axis

                color = 'tab:blue'
                # we already handled the x-label with ax1
                ax2.set_ylabel('Consumption (J)', )
                # ax2.plot(freq, df[df["tag"] == tag]["cpu_cons"], label="CPU Consumption", color='green', linestyle=':', linewidth=2)
                ax2.plot(x_list,
                        current_df["cpu_cons"],
                        label='CPU Consumption' ,
                        color='blue',
                        linestyle='--',
                        linewidth=2)
                ax2.tick_params(axis='y', labelcolor=color)

                # ax1.set_title('CP - Model comparison for node ' , fontsize=14)
                # ax1.set_xlabel('X', fontsize=12)
                # ax1.set_ylabel('Value', fontsize=12)
                ax1.grid(True, linestyle='--', alpha=0.5)
                ax1.legend(loc='upper left', fontsize=10)
                ax2.legend(loc='lower left', fontsize=10)
                # plt.tight_layout()
                output_file_name = file_name.replace("_processed.csv", tag+".png")

                plt.savefig(output_file_name)


def display_cluster_consumption_TO(file_name, x_list):
        df = pd.read_csv(file_name)
        for tag in df['tag'].unique():

                current_df = df[df['tag'] == tag]

                current_df = current_df[["duration","cpu_cons"]]
                current_df = current_df.groupby(np.arange(len(current_df)) // 100).mean()

                current_df['Tnorm'] = (current_df['duration'] - current_df['duration'].min()) / \
                (current_df['duration'].max() - current_df['duration'].min())
                current_df['Cons_cpu_norm'] = (current_df['cpu_cons'] - current_df['cpu_cons'].min()) / \
                (current_df['cpu_cons'].max() - current_df['cpu_cons'].min())
                current_df['TO'] = 0.5 * current_df['Tnorm'] + 0.5 * current_df['Cons_cpu_norm']


                fig, ax1 = plt.subplots(figsize=(12, 6))
                color = 'tab:red'
                ax1.set_xlabel('CPU Threads')
                ax1.set_ylabel('Trade-off')
                ax1.plot(x_list, current_df["TO"],
                        label="Trade-off curve for (0.5; 0.5)", color=color)
                ax1.tick_params(axis='y', labelcolor=color)

                # ax1.set_title('CP - Model comparison for node ' , fontsize=14)
                # ax1.set_xlabel('X', fontsize=12)
                # ax1.set_ylabel('Value', fontsize=12)
                ax1.grid(True, linestyle='--', alpha=0.5)
                ax1.legend(loc='upper left', fontsize=10)
                # ax2.legend(loc='lower left', fontsize=10)
                output_file_name = file_name.replace("_processed.csv", tag+"_tradeoff.png")
                plt.savefig(output_file_name)

display_cluster_consumption("/home/ppc/projects/dawak/res/result_cp_clustering10_processed.csv")
display_cluster_consumption_TO
# display_cluster_consumption('result_cp_clustering_processed.csv', list(range(1,23)))
# display_cluster_consumption('result_metr_clustering_processed.csv', list(range(1,23)))
# display_cluster_consumption('result_wiki_clustering_processed.csv', list(range(1,23)))
# display_cluster_consumption('result_windmill_clustering_processed.csv', list(range(1,23)))

# display_cluster_consumption_TO('result_cp_clustering_processed.csv', list(range(1,23)))
# display_cluster_consumption_TO('result_metr_clustering_processed.csv', list(range(1,23)))
# display_cluster_consumption_TO('result_wiki_clustering_processed.csv', list(range(1,23)))       
# display_cluster_consumption('result_windmill_clustering_processed.csv', list(range(1,23)))
      
# create_figures('result_wiki_processed.csv', freq, "gpu_cons")
# create_figures('result_cp_processed.csv', freq, "gpu_cons")
# create_figures('result_metr_processed.csv', freq, "gpu_cons")
# create_figures_tradeoff('result_wiki_processed.csv', freq, "gpu_cons")
# create_figures_tradeoff('result_cp_processed.csv', freq, "gpu_cons")
# create_figures_tradeoff('result_metr_processed.csv', freq, "gpu_cons")
