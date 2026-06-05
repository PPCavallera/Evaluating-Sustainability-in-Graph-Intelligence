from datasets_preparation.get_data_windmill_dcrnn import get_processed_data, get_prepared_dataloader
from models.DCRNN import DCRNNImpl
# from models.GMAN import GMANImpl
from models.GCONV_GRU import GCONVImpl
from models.DyGR import DygrImpl
from training.training_tgnn import training_loop, validation_loop
from pyJoules.energy_meter import measure_energy, EnergyContext
from pyJoules.device.rapl_device import RaplPackageDomain, RaplCoreDomain
from pyJoules.handler.csv_handler import CSVHandler
import traceback
from pyJoules.device.nvidia_device import NvidiaGPUDomain
csv_handler = CSVHandler('result_windmill.csv')


NB_PAST_VALUE = 8


X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor, edges_index, edges_attr = get_processed_data(
    nb_past=NB_PAST_VALUE)
train_dataloader, test_dataloader = get_prepared_dataloader(
    X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor, edges_index, edges_attr)


@measure_energy(handler=csv_handler)
def measure_training_energy(train_dataloader, model):
    training_loop(50, model, train_dataloader)
    return model


with EnergyContext(handler=csv_handler, start_tag='DYGR') as ctx:

    dygr = DygrImpl(NB_PAST_VALUE)
    try:
        measure_training_energy(train_dataloader, dygr)
    except Exception as e:
        print(traceback.format_exc())
        print("OOM Error")
        pass
    ctx.record(tag='gconv')

    gconv = GCONVImpl(NB_PAST_VALUE)
    try:
        measure_training_energy(train_dataloader, gconv)
    except Exception as e:
        print(traceback.format_exc())
        print("OOM Error")
        pass
    ctx.record(tag='dcrnn')

    dcrnn = DCRNNImpl(NB_PAST_VALUE)
    try:
        measure_training_energy(train_dataloader, dcrnn)
    except Exception as e:
        print(traceback.format_exc())
        print("OOM Error")
        pass

csv_handler.save_data()
