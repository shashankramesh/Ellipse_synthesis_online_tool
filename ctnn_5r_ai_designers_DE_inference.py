import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import scipy.io
import seaborn as sns
import h5py
import random

class CNN5R_encoder(nn.Module):
	def __init__(self):
		super(CNN5R_encoder, self).__init__()
		self.cnn = nn.Sequential(
		    nn.Conv2d(12, 32, kernel_size=3, stride=1, padding=1),  # Conv Layer 1
		    nn.PReLU(32),
		    nn.MaxPool2d(kernel_size=2, stride=2),

		    nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),  # Conv Layer 2
		    nn.PReLU(64),
		    nn.MaxPool2d(kernel_size=2, stride=2),

		    nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1), # Conv Layer 3
		    nn.PReLU(128),
		    nn.MaxPool2d(kernel_size=2, stride=2)
		)

		self.fc = nn.Sequential(
		    nn.Flatten(),
		    nn.Linear(128 * 8 * 8, 512),  # Fully connected layer 1
		    nn.PReLU(512),
		    nn.Linear(512, 128),            # Fully connected layer 2
		    nn.PReLU(128),
		    nn.Linear(128, 6),            # Fully connected layer 2
		    #nn.Sigmoid()
		)

	def forward(self, x):
		x = self.cnn(x)
		x = self.fc(x)
		return x


class CTNN5R_inference():

    def __init__(self, N_models, device):
        self.N_models = N_models
        self.device = device
        self.inv_models = []

        for models in range(self.N_models):
            net_inv = CNN5R_encoder().to(self.device)
            if models == 0:
                net_inv.load_state_dict(torch.load('TNN_models/CNN_5R_encoder_noise_DE_v7_'+str(models)+'.pth', weights_only=True, map_location=torch.device(self.device)))
            else:
                net_inv.load_state_dict(torch.load('TNN_models/CNN_5R_ai_designer_losses_noise_v7_FT'+str(models)+'.pth', weights_only=True, map_location=torch.device(self.device)))
            self.inv_models.append(net_inv)

    def predict(self, J_in, batch_size=128):
        dim_pred = []
        num_samples = J_in.shape[0]

        for model in self.inv_models:
            model.eval()
            with torch.no_grad():
	            output = model(J_in)
            
            # Concatenate all batches for the current model
            dim_pred.append(output)

        return torch.stack(dim_pred, dim=0)
	
class ServerInterface():
	def __init__ (self):
		self.Jimg = torch.zeros(64, 64, 12)

		self.Nmodels_five_bar = 20
		# Setup device
		self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
		print("Using device: ", self.device)

		self.five_bar_inference = CTNN5R_inference(self.Nmodels_five_bar, self.device) 

	def rotationMatrix(theta_batched):
		ct = torch.cos(theta_batched)
		st = torch.sin(theta_batched)
		return torch.stack((torch.stack((ct, st), dim=-1), torch.stack((-st, ct), dim=-1)), dim=-1)

	def ellipse2Image(self, ellipses):

		for ii in range(len(ellipses)):
			idx_x = int((ellipses[ii]['cx'] + 3.15)/0.1)
			idx_y = int((ellipses[ii]['cy'] + 3.15)/0.1)
			ellipse_ratio = ellipses[ii]['ry']/ellipses[ii]['rx']
			ellipse_orien = torch.tensor(ellipses[ii]['rotation'])
			self.Jimg[idx_x, idx_y, 0] = torch.cos(ellipse_orien)**2 + (ellipse_ratio**2)*torch.sin(ellipse_orien)**2
			self.Jimg[idx_x, idx_y, 1] = torch.cos(ellipse_orien)*torch.sin(ellipse_orien)*(1-ellipse_ratio) + 0.5
			self.Jimg[idx_x, idx_y, 2] = (ellipse_ratio**2)*torch.cos(ellipse_orien)**2 + torch.sin(ellipse_orien)**2

	def predict_five_bar(self, ellipses):
        
		self.ellipse2Image(ellipses)

		return self.five_bar_inference.predict(self.Jimg.unsqueeze(0).transpose(1, 3).to(self.device), 0).squeeze().to("cpu").detach().numpy()


#if __name__ == "__main__":

#	server_interface = ServerInterface()

#	Jimg = torch.zeros(64, 64, 12)

#	print(server_interface.predict_five_bar(Jimg))
