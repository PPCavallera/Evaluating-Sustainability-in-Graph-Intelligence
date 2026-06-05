from datasets_preparation.get_data_cp_dcrnn import get_processed_data, get_prepared_dataloader
from models.DCRNN import DCRNNImpl
# from models.GMAN import GMANImpl
from models.GCONV_GRU import GCONVImpl
from models.DyGR import DygrImpl
from training.training_tgnn import training_loop, validation_loop



NB_PAST_VALUE = 4


X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor, edges_index, edges_attr = get_processed_data(
    nb_past=NB_PAST_VALUE)
train_dataloader, test_dataloader = get_prepared_dataloader(
    X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor, edges_index, edges_attr)



def measure_training_energy(train_dataloader, test_dataloader, model):
    training_loop(50, model, train_dataloader)
    y_pred, y_true = validation_loop(model, test_dataloader)

    return model



dygr = DygrImpl(NB_PAST_VALUE)
measure_training_energy(train_dataloader, test_dataloader, dygr)


gconv = GCONVImpl(NB_PAST_VALUE)
measure_training_energy(train_dataloader, test_dataloader, gconv)


dcrnn = DCRNNImpl(NB_PAST_VALUE)
measure_training_energy(train_dataloader, test_dataloader, dcrnn)


