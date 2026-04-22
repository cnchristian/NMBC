'''Changelog
v2021.08.05 - Leo
    Remove write_blazed_grating
    Add write_blazed_grating_angle and write_blazed_grating_pixel

v2021.07.08 - Leo
    Add some default patterns

v2021.07.02 - Leo
    First version
'''
from datetime import datetime
from ctypes import cdll,c_long, c_ulong, c_uint32,byref,create_string_buffer,c_bool,c_char_p,c_int,c_int16,c_double, sizeof, c_voidp, c_uint, POINTER, c_ubyte
from datetime import datetime
import os
import numpy as np
from numpy import exp, pi, sin, cos, tan, abs, angle  # I don't want to use "np." all the time (np.abs and python's abs may have conflict)
import PIL


class SOLO_Meadowlark_SLM_class:
    def __init__(self, name=None, global_lut=None, regional_lut=None, lambda0_m=None):  # name='512x512' or '1920x1152'
        self.name = name
        assert lambda0_m!=None, 'ERROR. Please give lambda0_m. It helps generate some defult patterns'
        self.lambda0_m = lambda0_m    # [m]
        self.k0 = 2*pi/lambda0_m    # [rad/m]
        self.slm_lib = cdll.LoadLibrary(r'C:\Users\solop\Desktop\Complete SLM Correction\Camera-in-the-loop Training\SOLO_Meadowlark_SLM_pkg\SDK\Blink_C_wrapper.dll')
        #self.slm_lib = cdll.LoadLibrary(r'C:\Program Files\Meadowlark Optics\Blink OverDrive Plus\SDK\Blink_C_wrapper.dll')
        
        assert global_lut==None or regional_lut==None, "ERROR. Please only use one global_lut or regional_lut"

        ## Create SDK
        if self.name=='512x512':
            bit_depth = c_uint(8)  # 8 for 512x512 SLM; 12 for 1920x1152 SLM
        elif self.name=='1920x1152':
            bit_depth = c_uint(12)  # 8 for 512x512 SLM; 12 for 1920x1152 SLM
        else:
            raise AssertionError(f"ERROR. Name should be '512x512' or '1920x1152'")
        # importing WFC for 1920
        self.wfcPat=np.array(PIL.Image.open(r"C:\Program Files\Meadowlark Optics\Blink OverDrive Plus\WFC Files\slm6141_at532_WFC.bmp"))
        self.wfcPat=np.zeros_like(self.wfcPat)

        num_boards_found = c_uint()  # pass by ref
        constructed_okay = c_bool()  # pass by ref
        is_nematic_type = c_bool(1)  # 1 for Nematic Liquid Crystal SLM, 0 Ferroelectric Liquid Crystal
        RAM_write_enable = c_bool(1)  # should be set to 1
        use_GPU = c_bool(1)  # should be set to 1
        max_transients = c_uint(10)  # in most applications we recommend this parameter be set to 10
        lut_dir = os.path.dirname(os.path.abspath(__file__)) + os.sep + 'LUT Files' + os.sep
        static_regional_lut_file = None if regional_lut==None else bytes(lut_dir+regional_lut, 'utf-8')   # if a NULL is passed to this parameter, then ODP (OverDrive Plus) is disabled

        # print(f'Delete_SDK() return {self.slm_lib.Delete_SDK()}')
        self.slm_lib.Create_SDK(bit_depth, \
                                byref(num_boards_found), \
                                byref(constructed_okay), \
                                is_nematic_type, \
                                RAM_write_enable, \
                                use_GPU, \
                                max_transients, \
                                static_regional_lut_file)
        ## Check if SDK create ok
        print('constructed_okay.value ', constructed_okay.value)
        # if constructed_okay.value != 0:
        #     # Python ctypes assumes the return value is always int
        #     # We need to tell it the return type by setting restype
        #     self.slm_lib.Get_last_error_message.restype = c_char_p
        #     msg = self.slm_lib.Get_last_error_message()
        #     raise AssertionError(f"ERROR. Blink SDK was NOT created. Error message: {msg}")

        ## Get SLM information
        print (f"Found {num_boards_found.value} Meadowlark SLM(s)")
        assert num_boards_found.value == 1, f'ERROR. Only 1 Meadowlark SLM can connect to PC. Now is {num_boards_found.value}'
        self.board_number = c_uint(1)
        self.slm_height_pixels = self.slm_lib.Get_image_height(self.board_number)
        self.slm_width_pixels = self.slm_lib.Get_image_width(self.board_number)
        self.slm_img_size = c_uint(self.slm_height_pixels * self.slm_width_pixels)
        print(f'slm_width_pixels, slm_height_pixels = {self.slm_width_pixels}, {self.slm_height_pixels}')

        ## Setup SLM
        if self.name=='512x512' and (self.slm_height_pixels, self.slm_width_pixels)==(512, 512):
            self.slm_pixel_pitch_m = 15e-6  # in [m]
            self.slm_lib.Set_true_frames(c_int(6))
            print('TF set 6')
            '''This Set_true_frames function is only used by the 512 x 512 pixel SLM, and should NOT be called with the 1920 x 1152 pixel SLM.
            This function sets the DC balancing rate of the SLM. 
            This function should be called immediately after the constructor. 
            For Overdrive SLMs true frames should be set to 5, and or non-overdrive operation true frames should be set to 3.
            '''
            ## Set global look up table (LUT)
            if regional_lut == None:
                absolute_path_to_ltu = os.path.dirname(os.path.abspath(__file__)) + os.sep + 'LUT Files' + os.sep + str(global_lut)
                print(absolute_path_to_ltu)
                leo =  self.slm_lib.Load_LUT_file(self.board_number, bytes(absolute_path_to_ltu, 'utf-8'))
                if leo == 0:  # Load_LUT_file done
                    print(f"Global LUT '{global_lut}' loaded")
                else:  # Load_LUT_file fail
                    absolute_path_to_ltu = os.path.dirname(__file__) + os.sep + 'LUT Files' + os.sep + '8bit_linear.lut'
                    print(absolute_path_to_ltu)
                    leo = self.slm_lib.Load_LUT_file(self.board_number, bytes(absolute_path_to_ltu, 'utf-8'))
                    assert leo == 0, ('ERROR. Load_LUT_file has problem')
                    print('Global LUT linear 8bit loaded')
            else:  # regional_lut != None:
                print(f'Regional LTU = {static_regional_lut_file}')
            self.slm_lib.SLM_power(c_bool(1))
            '''This function is only used for the 512 x 512 pixel SLM.
            This function turns the SLM power on or off. 
            Passing 1 will turn on the SLM power, and passing 0 will turn off the SLM power. 
            Generally it is recommended that this function be called after a valid image is loaded to the SLM. 
            '''
        elif self.name=='1920x1152' and (self.slm_height_pixels, self.slm_width_pixels)==(1152, 1920):
            self.slm_pixel_pitch_m =  9.2e-6  # in [m]
            ## Set global look up table (LUT)
            if regional_lut == None:
                absolute_path_to_ltu = os.path.dirname(os.path.abspath(__file__)) + os.sep + 'LUT Files' + os.sep + str(global_lut)
                leo =  self.slm_lib.Load_LUT_file(self.board_number, bytes(absolute_path_to_ltu, 'utf-8'))
                if leo == 0:  # Load_LUT_file done
                    print(f"Global LTU '{global_lut}' loaded")
                else:  # Load_LUT_file fail
                    absolute_path_to_ltu = os.path.dirname(__file__) + os.sep + 'LUT Files' + os.sep + '12bit_linear.lut'
                    print(absolute_path_to_ltu)
                    leo = self.slm_lib.Load_LUT_file(self.board_number, bytes(absolute_path_to_ltu, 'utf-8'))
                    assert leo == 0, ('ERROR. Load_LUT_file has problem')
                    print('Global LUT linear 12bit loaded')
            else:  # regional_lut != None:
                print(f'Regional LTU = {static_regional_lut_file}')

        else:
            raise AssertionError(f"ERROR. SLM should be {self.name}. It's {self.slm_width_pixels}x{self.slm_height_pixels}")
        print(f'Meadowlark SLM {self.name} is ready\n')

        ## For write() function
        self.wait_for_trigger = c_bool(0)
        self.output_pulse = c_bool(1)
        self.trigger_timeout_ms = c_uint(5000)


        ## Grid for generating some defult patterns
        x = self.slm_pixel_pitch_m * np.arange(-self.slm_width_pixels//2, self.slm_width_pixels//2, 1)
        y = self.slm_pixel_pitch_m * np.arange(-self.slm_height_pixels//2, self.slm_height_pixels//2, 1)
        self.X, self.Y = np.meshgrid(x,y)  # [m]

        ## Some defult patterns Zero, Triangle, 255
        self.slm_img_zoer = np.zeros((self.slm_height_pixels, self.slm_width_pixels), dtype='uint8')
        with PIL.Image.open(r"C:\Users\solop\Desktop\meadowlark\SOLO_Meadowlark_SLM_pkg\Meadowlark_1920_triangle.bmp") as img:
            self.slm_img_triangle = self.map_to( np.asarray(img).mean(axis=2) )[:self.slm_height_pixels, :self.slm_width_pixels]
        self.slm_img_255 = 255 * np.ones((self.slm_height_pixels, self.slm_width_pixels), dtype='uint8')

        

       
    #### A function map from a~b to c~d (slm only accept 'uint8')
    def map_to(self, array, a=None, b=None, c=0, d=255, dtype='uint8'):
        ## map x from a~b to c~d → ans = (x-a) * (d-c)/(b-a) + c
        if a == None:
            a = 1.0*array.min()
        if b == None:
            b = 1.0*array.max()
        c, d = 1.0*c, 1.0*d  # Use float ∵There is ÷
        ans = (array-a) * (d-c)/(b-a) + c
        return ans.astype(dtype)




    #### A function to display pahse pattern onto SLM
    def write(self, phase_pattern):
        if phase_pattern.dtype != 'uint8':
            phase_pattern = phase_pattern.astype(dtype='uint8')
            print("Slm only accept uint8, converting by '.astype(dtype='uint8')' ")
        phase_pattern = phase_pattern + self.wfcPat
        self.slm_lib.Write_image(self.board_number, \
                                 phase_pattern.ctypes.data_as(POINTER(c_ubyte)), \
                                 self.slm_img_size, \
                                 self.wait_for_trigger, \
                                 self.output_pulse, \
                                 self.trigger_timeout_ms)
        self.slm_lib.ImageWriteComplete(self.board_number, self.trigger_timeout_ms)
        return None

    def write_zeros(self):
        self.write(self.slm_img_zoer)
        return self.slm_img_zoer

    def write_255(self):
        self.write(self.slm_img_255)
        return self.slm_img_255

    def write_triangle(self):
        self.write(self.slm_img_triangle)
        return self.slm_img_triangle
    
    def write_blazed_grating_angle(self, theta_x_deg=0.5, theta_y_deg=0.0):
        theta_x = np.deg2rad(theta_x_deg)  # [rad]
        theta_y = np.deg2rad(theta_y_deg)  # [rad]
        # blazed_grating = np.exp(1j * 2*pi/lambda0 * (sin(theta_x)*self.X + sin(theta_y)*self.Y))      # Slow
        # slm_img_blazed_grating = map_to(angle(blazed_grating), -pi, pi)                               # Slow
        slm_img_blazed_grating = (255.0 * (sin(theta_x)*self.X + sin(theta_y)*self.Y) / self.lambda0_m).astype('uint8')  # Fast, 2π cancel out, "astype('uint8')" acts like "mod 256"
        self.write(slm_img_blazed_grating)
        return slm_img_blazed_grating
    
    def write_blazed_grating_pixel(self, period_x_pix):
        pass

    def write_binary_grating(self, stripe_width_pixel, gray_value=255, region=-1):
        ## When making look up table, we typically use either 4 or 8 pixels per stripe
        slm_img_binary_grating = np.zeros((self.slm_height_pixels, self.slm_width_pixels), dtype='uint8')
        for i in range(stripe_width_pixel):
            slm_img_binary_grating[:, i::stripe_width_pixel*2] = gray_value
        if region != -1:  # Need to do masking
            mask = np.full_like(slm_img_binary_grating, False)
            M, N = slm_img_binary_grating.shape
            MK, NL = 8, 8   # After grouping, the shape is MK, NL
            K = M // MK     # For each group, height_pixels = K
            L = N // NL     # For each group, width_pixels = L
            mask_4d = mask.reshape(MK, K, NL, L)
            mask_4d[region//8, :, region%8, :] = True
            mask = mask_4d.reshape(M, N)
            slm_img_binary_grating *= mask
        self.write(slm_img_binary_grating)
        return slm_img_binary_grating

    def write_lens(self, focal_length_m):  # +f is converging lens
        lens = exp(1j * self.k0 * (self.X**2 + self.Y**2)/(2*focal_length_m) )
        slm_img_lens = self.map_to(angle(lens), -pi, pi)    
        self.write(slm_img_lens)
        return slm_img_lens




    def __enter__(self):
        return self

    def close(self):
        if self.name=='512x512':
            self.slm_lib.SLM_power(c_bool(0))
            '''This function is only used for the 512 x 512 pixel SLM.
            This function turns the SLM power on or off. 
            Passing 1 will turn on the SLM power, and passing 0 will turn off the SLM power. 
            Generally it is recommended that this function be called after a valid image is loaded to the SLM. 
            '''
        self.slm_lib.Delete_SDK()
        print(f'Close Meadowlark SLM {self.name} done\n')

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

