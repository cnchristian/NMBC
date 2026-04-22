import os
import numpy as np
import scipy.signal as signal
import matplotlib.pyplot as plt  # for plotting
import matplotlib
matplotlib.use('TkAgg')

npzfile = np.load("pm_record_all_regions.npz")
pm_record_all_regions = npzfile['pm_record_all_regions']


plt.figure()

for rgn, pm_record in enumerate(pm_record_all_regions):
    pm_record[:, 1] = signal.medfilt(pm_record[:, 1], 3)
    plt.plot(pm_record[:, 1]/np.max(pm_record[:, 1]),label=rgn)
    #np.savetxt("Cleaned Raw Data" + os.sep + f'Raw{rgn}.csv', pm_record, fmt='%d,%f')

plt.show()

plt.figure()

plt.plot(pm_record[:, 1] )
plt.show()

pm_record[:5, 1] = 0.275


#
# plt.figure()
#
# rgn= 27
# pm_record = pm_record_all_regions[rgn]
# pm_record[:, 1] = signal.medfilt(pm_record[:, 1], 3)
# plt.plot(pm_record[:, 1]/np.max(pm_record[:, 1]),label=rgn)
#
# rgn= 35
# pm_record = pm_record_all_regions[rgn]
# pm_record[:, 1] = signal.medfilt(pm_record[:, 1], 3)
# plt.plot(pm_record[:, 1]/np.max(pm_record[:, 1]),label=rgn)
#
# plt.legend()
# plt.show()
#
# import matplotlib.pyplot as plt
# import numpy as np
# from scipy import signal
#
#
# import matplotlib.pyplot as plt
# import numpy as np
# from scipy import signal
# import pandas as pd
#
# # Load the CSV file
# global_lut_file =  'C:\\Users\musta\PycharmProjects\Spectral_Spatial_Switch\meadowlark\SOLO_Meadowlark_SLM_pkg\LUT Files\\20241127t114301_slm5331_1300nm_global_Mustafa\Raw0.csv'
#
# global_lut_data = pd.read_csv(global_lut_file)
#
# # Assume that global_lut_data has two columns and we want to plot the second column.
# # Modify this depending on the actual structure of your CSV file.
# # Let's say the first column is 'x' and the second column is 'y'
# x_global = global_lut_data.iloc[:, 0]  # First column as x-axis
# y_global = global_lut_data.iloc[:, 1]  # Second column as y-axis
#
#
#
# # Create a figure for the plot
# plt.figure()
#
# # List of regions to plot (example)
# regions = np.arange(16,48)  # Replace with your desired list of regions
#
# # Loop over the list of regions to plot their data
# for rgn in regions:
#     # Get the pm_record for the region
#     pm_record = pm_record_all_regions[rgn]
#
#     # Apply median filter to the second column of pm_record
#     pm_record[:, 1] = signal.medfilt(pm_record[:, 1], 3)
#
#     # Normalize the data and plot it with a label (region number)
#     plt.plot(pm_record[:, 1] / np.max(pm_record[:, 1]), label=str(rgn))
#
# # Plot the global LUT data
# plt.plot(x_global, y_global / np.max(y_global), label='Global LUT', linestyle='--', linewidth=2, color='black')
#
# # Add labels and legend
# plt.xlabel('X-axis')
# plt.ylabel('Normalized Amplitude')
# plt.legend()
#
# # Show the plot
# plt.show()
#
#
# import numpy as np
# import matplotlib.pyplot as plt
# from scipy.optimize import curve_fit
# from scipy.signal import find_peaks, medfilt
#
# # Sample data (replace with your own x, y)
# x = x_global
# y = y_global / np.max(y_global)# y data with noise (replace with your data)
#
# # Apply a median filter to smooth the data and reduce noise
# smoothed_y = medfilt(y, kernel_size=9)  # Adjust kernel_size if needed
#
# # Find the peak of the smoothed data (local maxima)
# peaks, _ = find_peaks(smoothed_y, distance=5)  # Use distance to avoid detecting multiple nearby peaks
# peak_index = peaks[np.argmax(smoothed_y[peaks])]  # Index of the highest peak
#
# # Find the minima after the peak by limiting the search to the data after the peak
# x_after_peak = x[peak_index:]
# y_after_peak = smoothed_y[peak_index:]
#
# # Find the minima in the smoothed data after the peak (inverted signal for minima detection)
# minima, _ = find_peaks(-y_after_peak, distance=5)  # Minima are peaks in the reversed signal
# minima_index = minima[np.argmin(y_after_peak[minima])]  # Index of the lowest minima
#
# # Adjust the minima index to be relative to the full x data (not just after the peak)
# minima_index_full = peak_index + minima_index
#
# # Split data into before and after the peak
# x_before_peak = x[:peak_index]
# y_before_peak = smoothed_y[:peak_index]
#
# x_after_peak = x[peak_index:]
# y_after_peak = smoothed_y[peak_index:]
#
# x_after_peak = np.array(x_after_peak)
# y_after_peak = np.array(y_after_peak)
#
# # Define the cosine-squared function
# def cosine_squared(x, A, B, C, D):
#     return A * np.cos(B/255*2*np.pi * x - C) + D
#
# # Fit before the peak
# params_before, _ = curve_fit(cosine_squared, np.array(x_before_peak), y_before_peak, p0=[-1, 1, 0, 1],maxfev=50000)
# A1, B1, C1, D1 = params_before
#
# # Fit after the peak
# params_after, _ = curve_fit(cosine_squared, x_after_peak, y_after_peak, p0=[-1, 1, 0, 1],maxfev=50000)
# A2, B2, C2, D2 = params_after
#
# # Generate the fitted curves
# y_fit_before = cosine_squared(x_before_peak, A1, B1, C1, D1)
# y_fit_after = cosine_squared(x_after_peak, A2, B2, C2, D2)
#
# # Plot the original data and the fitted curves
# plt.figure(figsize=(8, 6))
# plt.plot(x, y, label='Original Data', color='blue', alpha=0.5)  # Show original noisy data
# plt.plot(x, smoothed_y, label='Smoothed Data', color='purple', linestyle='--')  # Show smoothed data
# plt.plot(x_before_peak, y_fit_before, label='Fitted Cosine² (Before Peak)', linestyle='--', color='red')
# plt.plot(x_after_peak, y_fit_after, label='Fitted Cosine² (After Peak)', linestyle='-.', color='green')
#
# # Mark the peak and minima
# plt.plot(x[peak_index], smoothed_y[peak_index], 'ko', label='Peak')
# plt.plot(x[minima_index_full], smoothed_y[minima_index_full], 'go', label='Minima')
#
# plt.legend()
# plt.xlabel('X')
# plt.ylabel('Y')
# plt.title('Cosine Squared Fit Before and After Peak')
# plt.show()