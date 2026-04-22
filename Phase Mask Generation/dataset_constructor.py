from utils.dataset_generator import dataset_generator
import yaml


with open("conf/config.yaml") as f:
    opt = yaml.load(f, Loader=yaml.FullLoader)

DG = dataset_generator(opt)

data_file = "results/synthetic_images_20000_20250522-125319.npy"

DG.construct_dataset(data_file, name="synthetic_low_pass_5000")