import h5py
import os
import shutil
import time
import yaml

import numpy as np

import torch
from torch.optim import AdamW
import torch.autograd as autograd
import torch.nn as nn

from matplotlib import pyplot as plt

from zigzag_model import MBC
from utils.batch_selector import batch_selector

#################################
#----------Parameters-----------#
#################################

dataset_name = "synthetic_2500"
dataset_size = 2500
split = 0.8
all_identical_enabled_layers = True

slm_cnn_enables = [True, True, True, True]
mirror_cnn_enable = False

COLLECTIVE_EPOCHS = 30
INDIVIDUAL_EPOCHS = 20
sim_batch_size = 50

#################################
#--------Initialization---------#
#################################

with open("Neural Multi-Bounce Cavity/conf/config.yaml") as f:
    opt = yaml.load(f, Loader=yaml.FullLoader)

device = opt['device']
model = MBC(opt)
dataset = h5py.File("Neural Multi-Bounce Cavity/datasets/{}.hdf5".format(dataset_name), 'r')

enabled_layers = dataset['enabled_layers']
input = dataset['input']
output = dataset['output']

train_len = int(dataset_size * split)
valid_len = dataset_size - train_len

BS = batch_selector(enabled_layers, input, output, train_len, valid_len)

#################################
#-----------Training------------#
#################################

params = list(model.parameters())
for i in range(len(model.slm_individual_cnns)):
        params += model.slm_individual_cnns[i].parameters()
model_optimizer = AdamW(params, lr=1e-3)

for param in model.mirror_cnn.parameters():
    param.requires_grad_(mirror_cnn_enable)

loss_fn = nn.MSELoss()
autograd.set_detect_anomaly(True)

def train_epoch(batch_size):
    running_model_loss = 0.

    for i in range(0, train_len, batch_size):
        model_loss = model_pass(i, batch_size)
        running_model_loss += model_loss
        print('  batch {} loss: {}'.format(i+batch_size , model_loss/batch_size))

    return running_model_loss / train_len

def model_pass(batch_start, batch_size):
    input_batch = torch.from_numpy(BS.get_input_train_batch(batch_start, batch_size)).to(model.device).float()
    output_batch = torch.from_numpy(BS.get_output_train_batch(batch_start, batch_size)).to(model.device).float()
    
    enabled_flags = enabled_layers[batch_start]
    for i in range(len(model.slm_individual_cnns)):
        for param in model.slm_individual_cnns[i].parameters():
            param.requires_grad = bool(enabled_flags[i])
    
    model_optimizer.zero_grad()

    modeled_output, energy_penalty = model(input_batch, slm_cnn_enables, mirror_cnn_enable)

    with torch.no_grad():
        s1 = (modeled_output * output_batch).mean(dim=[2, 3], keepdims=True) / (modeled_output * modeled_output).mean(dim=[2, 3], keepdims=True)

    penalized_loss = loss_fn(s1 * modeled_output, output_batch) + 1e-4*energy_penalty
    penalized_loss.backward()
    model_optimizer.step()

    with torch.no_grad():
        loss = loss_fn(s1 * modeled_output, output_batch)

    return loss.item()

def validate_epoch(batch_size):
    running_vloss = 0.0
    
    with torch.no_grad():
        for i in range (0, valid_len, batch_size):
            v_inc = torch.from_numpy(BS.get_input_valid_batch(i, batch_size)).to(device).float()
            v_out = torch.from_numpy(BS.get_output_valid_batch(i, batch_size)).to(device).float()

            voutputs = model(v_inc, slm_cnn_enables, mirror_cnn_enable)[0]
            s1 = (voutputs * v_out).mean(dim=[2, 3], keepdims=True) / (voutputs * voutputs).mean(dim=[2, 3], keepdims=True)
            vloss = loss_fn(s1 * voutputs, v_out)
            
            running_vloss += vloss.item()

    return running_vloss / valid_len

def check_gpu() -> None:
    if torch.cuda.is_available():
        print("CUDA is available. Here are the details of the CUDA devices:")
        for i in range(torch.cuda.device_count()):
            print(f"Device {i}: {torch.cuda.get_device_name(i)}")
            a = f"  CUDA Capability: {torch.cuda.get_device_properties(i).major}.{torch.cuda.get_device_properties(i).minor},"
            b = f"  Multiprocessors: {torch.cuda.get_device_properties(i).multi_processor_count}"
            print(f"{a+b}")
            print(f"  Memory")
            print(f"    {torch.cuda.get_device_properties(i).total_memory / (1024 ** 3):.2f} GB: Total Memory")
            print(f"    {torch.cuda.memory_reserved(i) / (1024 ** 3):.2f} GB: PyTorch current Reserved Memory")
            print(f"    {torch.cuda.memory_allocated(i) / (1024 ** 3):.2f} GB: PyTorch current Allocated Memory")
            print(f"    {torch.cuda.max_memory_reserved(i) / (1024 ** 3):.2f} GB: PyTorch max ever Reserved Memory")
            print(f"    {torch.cuda.max_memory_allocated(i) / (1024 ** 3):.2f} GB: PyTorch max ever Allocated Memory")
    else:
        print("CUDA is NOT available")

def do_epoch(epoch, path, training_loss, validation_loss, best_valid_loss):
    print('EPOCH {}'.format(epoch + 1))
    start_time = time.time()

    if all_identical_enabled_layers:
        BS.scramble_data(1)
    else:
        BS.scramble_data(sim_batch_size)

    model.train(True)
    train_loss = train_epoch(sim_batch_size)

    model.eval()
    valid_loss = validate_epoch(sim_batch_size)

    print('LOSS train {} validate {}'.format(train_loss, valid_loss))

    check_gpu()

    training_loss.append(train_loss)
    validation_loss.append(valid_loss)

    if valid_loss < best_valid_loss:
        best_valid_loss = valid_loss
        torch.save(model.state_dict(), path + "best_model.pth")

    with open(path + "loss.csv", "a") as f:
        f.write(str(epoch) + "," + str(train_loss) + "," + str(valid_loss) + "\n")

    if epoch > 0:
        x = np.arange(1, epoch+2)
        plt.plot(x, training_loss, label='Training Loss')
        plt.plot(x, validation_loss, label='Validation Loss')
        plt.legend()
        plt.yscale('log')
        plt.title('Loss over Epochs')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.savefig(path + "loss.png")
        plt.close()

    end_time = time.time()
    print("Epoch took {}s".format(end_time-start_time))

#################################
#---------Summarization---------#
#################################

def generate_summary(name, enable_cnns):
    system_in_real = model.trainable_input[0][0][0].clone().detach().cpu().numpy()
    system_in_imag = model.trainable_input[1][0][0].clone().detach().cpu().numpy()
    system_in = system_in_real + 1j * system_in_imag
    system_in_amp = np.absolute(system_in)
    system_in_phase = np.angle(system_in)

    bpm_aperture = opt['bpm']['aperture_size_pix']
    plane_wave = torch.ones((1, 1, 2*bpm_aperture, 2*bpm_aperture), dtype=torch.cfloat).to(model.device)

    with torch.no_grad():
        mirror_output = model.mirror_cnn(plane_wave).detach().cpu().numpy()
        mirror_output_amp = np.absolute(mirror_output[0][0])
        mirror_output_phase = np.angle(mirror_output[0][0])

        aperture_count = opt['system']['aperture_count']
        effect_amp = np.zeros(shape=(aperture_count, 2*bpm_aperture, 2*bpm_aperture))
        effect_phase = np.zeros(shape=(aperture_count, 2*bpm_aperture, 2*bpm_aperture))
        for i in range(aperture_count):
            effect = model.slm_individual_cnns[i](plane_wave).detach().cpu().numpy()
            effect_amp[i] = np.absolute(effect[0][0])
            effect_phase[i] = np.angle(effect[0][0])

        if not enable_cnns:
            modeled_out = model(torch.from_numpy(input[0:1]).to(device).float(), [False, False, False, False], False)[0][0][0].detach().cpu().numpy()
        else:
            modeled_out = model(torch.from_numpy(input[0:1]).to(device).float(), slm_cnn_enables, mirror_cnn_enable)[0][0][0].detach().cpu().numpy()

    target_out = output[0][0]

    return (name, (system_in_amp.copy(), system_in_phase.copy()), (mirror_output_amp.copy(), mirror_output_phase.copy()), (effect_amp.copy(), effect_phase.copy()), modeled_out.copy(), target_out.copy())

def calculate_PSNR(name, batch_size, enable_cnns):
    psnrs = np.zeros(train_len)

    with torch.no_grad():
        for i in range (0, train_len, batch_size):
            u_inc = torch.from_numpy(input[i:i+batch_size]).to(model.device).float()
            if not enable_cnns:
                u_out = model(u_inc, [False, False, False, False], False)[0].detach().cpu().numpy()
            else:
                u_out = model(u_inc, slm_cnn_enables, mirror_cnn_enable)[0].detach().cpu().numpy()
            u_out = u_out / np.mean(u_out, axis=(1, 2, 3), keepdims=True) * np.mean(output[i:i+batch_size], axis=(1, 2, 3), keepdims=True)
            
            psnrs[i:i+batch_size] = 10*np.log10((255**2) / np.mean((u_out - output[i:i+batch_size])**2, axis=(1, 2, 3)))

    return (name, psnrs)

def compare(path, state_1, state_2, PSNR_1, PSNR_2):
    print("\n")
    aperture_count = opt['system']['aperture_count']
    graph_count = aperture_count + 4

    #-----  Summarize States -----#
    for state in (state_1, state_2):
        print("Summary of", state[0])
        f = plt.figure(figsize=(graph_count*4, 6))
        gs = f.add_gridspec(2,graph_count)

        (axs1_amp, axs1_phase) = (f.add_subplot(gs[0, 0]), f.add_subplot(gs[1, 0]))
        p1_amp = axs1_amp.imshow(state[1][0])
        axs1_amp.set_title("Input Amplitude")
        f.colorbar(p1_amp, ax=axs1_amp, location='right', shrink=0.7)
        p1_phase = axs1_phase.imshow(state[1][1] % (2*np.pi))
        axs1_phase.set_title("Input Phase")
        f.colorbar(p1_phase, ax=axs1_phase, location='right', shrink=0.7)

        (axs2_amp, axs2_phase) = (f.add_subplot(gs[0, 1]), f.add_subplot(gs[1, 1]))
        p2_amp = axs2_amp.imshow(state[2][0])
        axs2_amp.set_title("Mirror Effect Amplitude")
        f.colorbar(p2_amp, ax=axs2_amp, location='right', shrink=0.7)
        p2_phase = axs2_phase.imshow(state[2][1])
        axs2_phase.set_title("Mirror Effect Phase")
        f.colorbar(p2_phase, ax=axs2_phase, location='right', shrink=0.7)

        for i in range(aperture_count):
            (axs_amp, axs_phase) = (f.add_subplot(gs[0, i+2]), f.add_subplot(gs[1, i+2]))
            p_amp = axs_amp.imshow(state[3][0][i])
            axs_amp.set_title("SLM Effect Amplitude {}".format(i))
            f.colorbar(p_amp, ax=axs_amp, location='right', shrink=0.7)
            p_phase = axs_phase.imshow(state[3][1][i])
            axs_phase.set_title("SLM Effect Phase {}".format(i))
            f.colorbar(p_phase, ax=axs_phase, location='right', shrink=0.7)

        axs3 = f.add_subplot(gs[:, -2])
        p3 = axs3.imshow(state[-2])
        axs3.set_title("Simulated Output")
        f.colorbar(p3, ax=axs3, location='right', shrink=0.7)

        axs4 = f.add_subplot(gs[:, -1])
        p4 = axs4.imshow(state[-1])
        axs4.set_title("Experimental Output")
        f.colorbar(p4, ax=axs4, location='right', shrink=0.7)

        plt.savefig(path + "{} summary.png".format(state[0]))
        plt.close()

        print("\n")
    
    average_improvement = 10*np.log10(np.mean(np.pow(10, (PSNR_2[1]-PSNR_1[1])/10)))
    pos_std_improvement = 10*np.log10(np.std(np.pow(10, (PSNR_2[1]-PSNR_1[1])/10))+np.pow(10, average_improvement/10))
    neg_std_improvement = 10*np.log10(np.pow(10, average_improvement/10)-np.std(np.pow(10, (PSNR_2[1]-PSNR_1[1])/10)))

    print("Z = -1 Improvement: ", neg_std_improvement)
    print("Z =  0 Improvement: ", average_improvement)
    print("Z =  1 Improvement: ", pos_std_improvement)
    
    plt.scatter(PSNR_1[1], PSNR_2[1] - PSNR_1[1])
    plt.xlabel(PSNR_1[0])
    plt.ylabel('{} - {}'.format(PSNR_2[0], PSNR_1[0]))
    plt.title('PSNR Comparison')
    plt.axhline(y = pos_std_improvement, color = 'g', linestyle = (5, (10, 3))) 
    plt.axhline(y = average_improvement, color = 'r', linestyle = 'dashed') 
    plt.axhline(y = neg_std_improvement, color = 'g', linestyle = (5, (10, 3))) 
    plt.savefig(path + "PSNR STD {} vs {}.png".format(state_1[0], state_2[0]))
    plt.close()

    print("\n")

    difference = PSNR_2[1]-PSNR_1[1]

    min_improvement = np.min(difference)
    quantile_25_improvement = np.quantile(difference, 0.25)
    median_improvement = np.median(difference)
    quantile_75_improvement = np.quantile(difference, 0.75)
    max_improvement = np.max(difference)


    print("Min Improvement: ", min_improvement)
    print("25th Percentile Improvement: ", quantile_25_improvement)
    print("Median Improvement: ", median_improvement)
    print("75th Percentile Improvement: ", quantile_75_improvement)
    print("Max Improvement: ", max_improvement)

    plt.scatter(PSNR_1[1], difference)
    plt.xlabel(PSNR_1[0])
    plt.ylabel('{} - {}'.format(PSNR_2[0], PSNR_1[0]))
    plt.title('PSNR Comparison')
    plt.axhline(y = quantile_75_improvement, color = 'g', linestyle = (5, (10, 3))) 
    plt.axhline(y = median_improvement, color = 'r', linestyle = 'dashed') 
    plt.axhline(y = quantile_25_improvement, color = 'g', linestyle = (5, (10, 3))) 
    plt.savefig(path + "PSNR Quantile {} vs {}.png".format(state_1[0], state_2[0]))
    plt.close()
    
    
    initial_average = 10*np.log10(np.mean(np.pow(10, (PSNR_1[1])/10)))
    print("Initial average: {}".format(initial_average))


#################################
#---------Training Loop---------#
#################################


STATE_1 = generate_summary('Initial State', enable_cnns=False)
PSNR_1 = calculate_PSNR('Initial', sim_batch_size, enable_cnns=False)

training_loss = []
validation_loss = []
best_valid_loss = np.inf

folder_name = dataset_name + " " + time.strftime("%Y%m%d-%H%M%S")
path = "Neural Multi-Bounce Cavity/results/{}/".format(folder_name)
os.makedirs(path)

with open(path + "loss.csv", "a") as f:
    f.write("Epoch,Train Loss,Valid Loss\n")

epoch_number = 0
for _ in range(COLLECTIVE_EPOCHS):
    do_epoch(epoch_number, path, training_loss, validation_loss, best_valid_loss)
    epoch_number += 1

print("Spliting CNNs")
model.unbind_slm_cnns()
model_optimizer = AdamW(params, lr=2e-4)
shutil.copy(path + "best_model.pth", path + "best_bound_model.pth")
STATE_2 = generate_summary('Intermediate State', enable_cnns=True)
PSNR_2 = calculate_PSNR('Intermediate', sim_batch_size, enable_cnns=True)

for _ in range(INDIVIDUAL_EPOCHS):
    do_epoch(epoch_number, path, training_loss, validation_loss, best_valid_loss)
    epoch_number += 1

STATE_3 = generate_summary('Final State', enable_cnns=True)
PSNR_3 = calculate_PSNR('Final', sim_batch_size, enable_cnns=True)

compare(path, STATE_1, STATE_2, PSNR_1, PSNR_2)
compare(path, STATE_2, STATE_3, PSNR_2, PSNR_3)
compare(path, STATE_1, STATE_3, PSNR_1, PSNR_3)