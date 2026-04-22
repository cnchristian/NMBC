import h5py
import numpy as np
import time
from utils.camera_handler import camera
import utils.image_handler as ih
from pkgs.SOLO_Meadowlark_SLM_pkg.SOLO_Meadowlark_SLM_mod import SOLO_Meadowlark_SLM_class
from zigzag_model import MBC

class dataset_generator():
    def __init__(self, opt):
        self.opt = opt
        self.model = MBC(opt)
        self.IH = ih.ImageHandler(opt, self.model)


    def get_next_data(self, input_data, slm, cam, sleep_time): 
        enabled_layers = np.array([[True,True,True,True]])
        input = input_data

        output_aperture = self.opt['output']['aperture_size_pix']
        output = np.zeros((1, 1, 2*output_aperture, 2*output_aperture))

        slm_img = self.IH.assemble_SLM_image_np(input)[0][0]
        slm_img = (256 * slm_img / (2 * np.pi)).astype(np.uint8)

        slm.write(slm_img)
        time.sleep(sleep_time)
        frame = cam.capture_image()

        output[0, 0] = self.IH.get_output_aperture(np.expand_dims(np.sqrt(frame), axis=(0,1)))

        return enabled_layers, input, output
    
    
    def get_all_data(self, path, data_file):
        resolution = self.opt['slm']['resolution']
        wavelength_um = self.opt['beam']['wavelength_um']
        lut_file = self.opt['slm']['lut_file']

        slm = SOLO_Meadowlark_SLM_class(resolution, lambda0_m=wavelength_um*1e6, global_lut=lut_file)
        cam = camera(self.opt)     
        sleep_time = self.opt['camera']['inter_frame_delay_s']        

        synthetic_images = np.load(data_file)

        for i in range(0, synthetic_images.shape[0], 4):
            input_data = np.expand_dims(synthetic_images[i:i+4], axis=0)

            enabled_layers, input, output = self.get_next_data(input_data, slm, cam, sleep_time)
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


    def construct_dataset(self, data_file, name="test"):        
        path = "datasets/{}.hdf5".format(name)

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
            
        self.get_all_data(path, data_file)