Modify dataset_name, dataset_size, dataset_split, and dataset_seed to set the parameters for the generated dataset.
New experimental data will only be captured if the dataset name is not already used (Beware this could lead to a seed mismatch, fixing this is TODO)

Use slm_cnn_disables and mirror_cnn_disable to choose which cnns will be turned off for the optimization.
The params list of the optimizer can also be modified to choose what can be affected.

Results will be generated in a folder with the name of the dataset and a timestamp of the run.
This folder will include a multitude of plots and sample inputs to the system including loss and PSNR improvement.
Any new metrics desired can be written to this folder.

If training must be interrupted, the final 3 lines of code
    STATE_2 = generate_summary('Final State')
    PSNR_2 = calculate_PSNR('Final', batch_size)
    compare(STATE_1, STATE_2, PSNR_1, PSNR_2, output_directory)
can be run before restarting the kernel to complete the data logging.