import h5py
import numpy as np
import time
from utils.camera_handler import camera
from utils.data_generator import data_generator
import utils.image_handler as ih
from pkgs.SOLO_Meadowlark_SLM_pkg.SOLO_Meadowlark_SLM_mod import SOLO_Meadowlark_SLM_class
from zigzag_model import MBC

import matplotlib.pyplot as plt

class dataset_generator():
    def __init__(self, opt):
        self.opt = opt
        self.model = MBC(opt)
        self.DG = data_generator(opt)
        self.IH = ih.ImageHandler(opt, self.model)


    def get_next_data(self, batch_size, slm, cam, sleep_time): 
        enabled_layers, input = self.DG.get_next(batch_size)

        output_aperture = self.opt['output']['aperture_size_pix']
        output = np.zeros((batch_size, 1, 2*output_aperture, 2*output_aperture))

        for i in range(batch_size):
            slm_img = self.IH.assemble_SLM_image_np(input[i:i+1].detach().cpu().numpy())[0][0]
            slm_img = (256 * slm_img / (2 * np.pi)).astype(np.uint8)

            slm.write(slm_img)
            time.sleep(sleep_time)
            frame = cam.capture_image()

            output[i, 0] = self.IH.get_output_aperture(np.expand_dims(np.sqrt(frame), axis=(0,1)))

        return enabled_layers, input, output
    
    
    def get_all_data(self, path, batch_size, dataset_size):
        resolution = self.opt['slm']['resolution']
        wavelength_um = self.opt['beam']['wavelength_um']
        lut_file = self.opt['slm']['lut_file']

        slm = SOLO_Meadowlark_SLM_class(resolution, lambda0_m=wavelength_um*1e6, global_lut=lut_file)
        cam = camera(self.opt)     
        sleep_time = self.opt['camera']['inter_frame_delay_s']             

        for i in range(dataset_size//batch_size):
            print("Generating batch {}".format(i))
            enabled_layers, input, output = self.get_next_data(batch_size, slm, cam, sleep_time)
            self.append_to_hdf5(enabled_layers, path, 'enabled_layers')
            self.append_to_hdf5(input, path, 'input')
            self.append_to_hdf5(output, path, 'output')


    def append_to_hdf5(self, new_data, filename, dataset_name):
        with h5py.File(filename, 'a') as f:
            dset = f[dataset_name]
            current_size = dset.shape[0]
            new_size = current_size + new_data.shape[0]
            
            dshape = dset.shape
            dshape = (new_size, *dshape[1:])
            dset.resize(dshape)

            dset[current_size:new_size, :] = new_data


    def generate_dataset(self, name="test", batch_size=2, dataset_size=10, seed=0):        
        path = "../datasets/{}_{}.hdf5".format(name, seed)

        aperture_count = self.opt['system']['aperture_count']
        input_aperture = self.opt['slm']['aperture_size_pix']
        output_aperture = self.opt['output']['aperture_size_pix']

        with h5py.File(path, 'w') as f:
            maxshape_enabled_layers = (None, aperture_count)
            maxshape_input = (None, aperture_count, 2*input_aperture, 2*input_aperture)  # Allow unlimited rows
            maxshape_output = (None, 1, 2*output_aperture, 2*output_aperture)
            f.create_dataset('enabled_layers', shape=(0, aperture_count),
                                    maxshape=maxshape_enabled_layers, dtype='float32', chunks=True)
            f.create_dataset('input', shape=(0, aperture_count, 2*input_aperture, 2*input_aperture),
                                    maxshape=maxshape_input, dtype='float32', chunks=True)
            f.create_dataset('output', shape=(0, 1, 2*output_aperture, 2*output_aperture),
                                    maxshape=maxshape_output, dtype='float32', chunks=True)
            
        self.DG.enable_determinism()
        self.DG.set_seed(seed)
        self.get_all_data(path, batch_size, dataset_size)
        self.DG.disable_determinism()