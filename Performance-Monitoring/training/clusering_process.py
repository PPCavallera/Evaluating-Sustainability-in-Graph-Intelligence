from sklearn.cluster import AgglomerativeClustering, KMeans
from training.spectral_clustering import spectralClustering
from pyJoules.energy_meter import measure_energy, EnergyContext
from pyJoules.device.rapl_device import RaplPackageDomain, RaplCoreDomain
from pyJoules.handler.csv_handler import CSVHandler
from pyJoules.device.nvidia_device import NvidiaGPUDomain


def clusering_process(df, edges, nb_cluster, csv_name):
    csv_handler = CSVHandler(csv_name)
    with EnergyContext(handler=csv_handler, domains=[RaplCoreDomain(0), NvidiaGPUDomain(0)], start_tag='SC') as ctx:
        _, _, sc_labels = spectralClustering(edges, nb_cluster)
        # print(sc_labels.shape)
        ctx.record(tag='KM')
        km = KMeans(nb_cluster)
        km_labels = km.fit_predict(df)
        # print(km_labels.shape)
        ctx.record(tag='HC')
        hc = AgglomerativeClustering(nb_cluster)
        hc_labels = hc.fit_predict(df)
        # print(hc_labels.shape)
    csv_handler.save_data()
