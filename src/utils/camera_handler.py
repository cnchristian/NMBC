from pyueye import ueye
import numpy as np
import cv2

class camera():
    def __init__(self, opt):
        """
        Initialize the camera with the given options.

        Args:
            opt (dict): A dictionary containing all system parameters including camera exposure time and physical rotation.

        Returns:
            None
        """

        self.exposure_time = opt['camera']['exposure_time_ms']
        self.output_rotation = opt['output']['rotation_deg']

        #---- Camera Initialization ----#
        self.hCam = ueye.HIDS(0)  # 0: first available camera;  1-254: The camera with the specified camera ID
        self.sInfo = ueye.SENSORINFO()
        self.cInfo = ueye.CAMINFO()
        self.pcImageMemory = ueye.c_mem_p()
        self.MemID = ueye.int()
        self.rectAOI = ueye.IS_RECT()
        self.pitch = ueye.INT()
        self.nBitsPerPixel = ueye.INT(8)  # 24: bits per pixel for color mode; take 8 bits per pixel for monochrome
        self.m_nColorMode = ueye.INT()  # Y8/pipRGB16/RGB24/REG32
        self.bytes_per_pixel = int(self.nBitsPerPixel / 8)
        self.exposure_time = ueye.double(self.exposure_time)

        # Starts the driver and establishes the connectionp to the camera
        nRet = ueye.is_InitCamera(self.hCam, None)
        if nRet != ueye.IS_SUCCESS:
            print("is_InitCamera ERROR")

        # Reads out the data hard-coded in the non-volatile camera memory and writes it to the data structure that cInfo points to
        nRet = ueye.is_GetCameraInfo(self.hCam, self.cInfo)
        if nRet != ueye.IS_SUCCESS:
            print("is_GetCameraInfo ERROR")

        # You can query additional information about the sensor type used in the camera
        nRet = ueye.is_GetSensorInfo(self.hCam, self.sInfo)
        if nRet != ueye.IS_SUCCESS:
            print("is_GetSensorInfo ERROR")

        nRet = ueye.is_ResetToDefault(self.hCam)
        if nRet != ueye.IS_SUCCESS:
            print("is_ResetToDefault ERROR")

        self.m_nColorMode = ueye.IS_CM_MONO8
        self.nBitsPerPixel = ueye.INT(8)
        self.bytes_per_pixel = int(self.nBitsPerPixel / 8)

        nRet = ueye.is_AOI(self.hCam, ueye.IS_AOI_IMAGE_GET_AOI, self.rectAOI, ueye.sizeof(self.rectAOI))
        if nRet != ueye.IS_SUCCESS:
            print("is_AOI ERROR")

        self.camera_width = self.rectAOI.s32Width
        self.camera_height = self.rectAOI.s32Height
        print("Maximum image width:\t", self.camera_width)
        print("Maximum image height:\t", self.camera_height)

        nRet = ueye.is_AllocImageMem(self.hCam, self.camera_width, self.camera_height, self.nBitsPerPixel, self.pcImageMemory, self.MemID)
        if nRet != ueye.IS_SUCCESS:
            print("is_AllocImageMem ERROR")
        else:
            # Makes the specified image memory the active memory
            nRet = ueye.is_SetImageMem(self.hCam, self.pcImageMemory, self.MemID)
            if nRet != ueye.IS_SUCCESS:
                print("is_SetImageMem ERROR")
            else:
                # Set the desired color mode
                nRet = ueye.is_SetColorMode(self.hCam, self.m_nColorMode)

                # Activates the camera's live video mode (free run mode)
        nRet = ueye.is_CaptureVideo(self.hCam, ueye.IS_DONT_WAIT)
        if nRet != ueye.IS_SUCCESS:
            print("is_CaptureVideo ERROR")

        # Enables the queue mode for existing image memory sequences
        nRet = ueye.is_InquireImageMem(self.hCam, self.pcImageMemory, self.MemID, self.camera_width, self.camera_height, self.nBitsPerPixel, self.pitch)
        if nRet != ueye.IS_SUCCESS:
            print("is_InquireImageMem ERROR")
        else:
            print("Press q to stop live camera recording")

        nRet = ueye.is_Exposure(self.hCam, ueye.IS_EXPOSURE_CMD_SET_EXPOSURE, self.exposure_time, ueye.sizeof(self.exposure_time))


    def rotate_image(self, image, angle):
        """
        Rotate the image by the given angle.
        
        Args:
            image (numpy.ndarray): The input image to rotate.
            angle (float): The angle in degrees to rotate the image.
        
        Returns:
            numpy.ndarray: The rotated image.
        """

        image_center = tuple(np.array(image.shape[1::-1]) / 2)
        rot_mat = cv2.getRotationMatrix2D(image_center, angle, 1.0)
        result = cv2.warpAffine(image, rot_mat, image.shape[1::-1], flags=cv2.INTER_LINEAR)
        return result


    def capture_image(self):
        """
        Capture an image from the camera.

        Args:
            None
        
        Returns:
            numpy.ndarray: The captured image.
        """

        array = ueye.get_data(self.pcImageMemory, self.camera_width, self.camera_height, self.nBitsPerPixel, self.pitch, copy=False)
        frame = np.reshape(array, (self.camera_height.value, self.camera_width.value, self.bytes_per_pixel))
        frame = self.rotate_image(frame[:,:,0], self.output_rotation)

        return (frame).copy()
    

    def close(self):
        """
        Close the camera connection and free the image buffer.
        
        Args:
            None
            
        Returns:
            None
        """

        ueye.is_FreeImageMem(self.hCam, self.pcImageMemory, self.MemID)
        ret = ueye.is_StopLiveVideo(self.hCam, ueye.IS_FORCE_VIDEO_STOP)
        print(f"StopLiveVideo returns {ret}")
        ret = ueye.is_ExitCamera(self.hCam)
        print(f"ExitCamera returns {ret}")