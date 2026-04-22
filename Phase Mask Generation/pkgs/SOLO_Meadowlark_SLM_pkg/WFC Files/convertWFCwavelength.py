import PIL
import numpy as np
import matplotlib.pyplot as plt  # for plotting
newWL = 850
origWL = 1064
wfcPat=np.array(PIL.Image.open(r"C:\Users\musta\PycharmProjects\Spectral_Spatial_Switch\meadowlark\SOLO_Meadowlark_SLM_pkg\WFC Files\slm6230_at1064_WFC.bmp"))
plt.imshow(2*np.pi*wfcPat/255.0); plt.colorbar()
wfc532 = 2*np.pi*wfcPat/255.0

unwWfc532 = np.unwrap(wfc532)
unwWfc532_2 = unwWfc532.copy()
#unwWfc532_2[:144,:] = unwWfc532_2[:144,:]-2*np.pi
unwWfc1030 = origWL*unwWfc532_2/newWL
unwWfc1030_255 = 255*unwWfc1030/(2*np.pi)
unwWfc1030_255_8 = unwWfc1030_255.astype('uint8')
plt.imshow(unwWfc1030_255_8); plt.colorbar()

im = PIL.Image.fromarray(unwWfc1030_255_8)
im.save(r"slm6230_at850_WFC.bmp")