import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import random
import pandas as pd
from itertools import product
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.special import erfc
import matplotlib.pyplot as plt

def hamming_15_11_matrices():
    H = np.array([[int(b) for b in f"{i:04b}"] for i in range(1, 16)]).T
    parity_idx = [0, 1, 3, 7]
    data_idx = [i for i in range(15) if i not in parity_idx]
    P = H[:, data_idx].T
    G = np.concatenate((np.eye(11, dtype=int), P), axis=1)  
    H = np.concatenate((P.T, np.eye(4, dtype=int)), axis=1) 
    return H, G

def sequence_generation(code, G):
    k = code[1]
    all_sequences = np.array(list(product([0, 1], repeat=k)), dtype=int) 
    coded_sequences = (np.dot(all_sequences, G) % 2).astype(int) 
    all_sequences_bpsk = 2 * all_sequences - 1
    coded_sequences_bpsk = 2 * coded_sequences - 1
    return coded_sequences_bpsk, all_sequences_bpsk

def add_channel_noise(dataset, variance):
    noisy_dataset = np.array(dataset, dtype=float) 
    noise = np.random.normal(0, np.sqrt(variance), noisy_dataset[:, :15].shape)
    noisy_dataset[:, :15] += noise
    return noisy_dataset

H, G = hamming_15_11_matrices()
print("Using Hamming (15,11) code...")
code = [15, 11]
iterations = 100
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
noise_var = [0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05]
coded, data_sequences = sequence_generation(code, G)
df_coded = pd.DataFrame(coded, columns=[f"bit{i+1}" for i in range(15)])
df_data  = pd.DataFrame(data_sequences, columns=[f"bit{15+i+1}" for i in range(11)])  
df = pd.concat([df_coded, df_data], axis=1) 
print("Dataframe shape:", df)
extended_datas = []
for _ in range(iterations):
    for var in noise_var:
        noisy_data = add_channel_noise(df.values, variance=var)
        df_noisy = pd.DataFrame(noisy_data, columns=[f"bit{i+1}" for i in range(df.shape[1])])
        y = df_noisy.iloc[:, :15]
        syndromes = np.dot(y, H.T)
        df_synd = pd.DataFrame(syndromes, columns=[f"s{i+1}" for i in range(4)])
        df_noisy = pd.concat([df_noisy, df_synd], axis=1)
        df_noisy["var"] = var
        extended_datas.append(df_noisy)
final_dataset = pd.concat(extended_datas, ignore_index=True)
# print("Sample rows of final_dataset:")
# print(final_dataset.head())
final_dataset.to_csv("Hamming_data.csv", index=False)
# print("\nDataset saved as 'Hamming_data.csv'")
x_cols = [f"bit{i+1}" for i in range(15)] + [f"s{i+1}" for i in range(4)]
y_cols = [f"bit{15+i+1}" for i in range(11)]
X_recv = final_dataset[[f"bit{i+1}" for i in range(15)]].values
X_synd = final_dataset[[f"s{i+1}" for i in range(4)]].values
Y_data = final_dataset[[f"bit{15+i+1}" for i in range(11)]].values

x_recv_train, x_recv_test, \
x_synd_train, x_synd_test, \
y_train, y_test = train_test_split(
    X_recv, X_synd, Y_data,
    test_size=0.2, random_state=42
)
scaler_recv = StandardScaler()
x_recv_train_scaled = scaler_recv.fit_transform(x_recv_train)
x_recv_test_scaled  = scaler_recv.transform(x_recv_test)
scaler_synd = StandardScaler()
x_synd_train_scaled = scaler_synd.fit_transform(x_synd_train)
x_synd_test_scaled  = scaler_synd.transform(x_synd_test)
scaler_y = StandardScaler()
y_train_scaled = scaler_y.fit_transform(y_train)
y_test_scaled  = scaler_y.transform(y_test)
x_train_scaled = np.concatenate((x_recv_train_scaled, x_synd_train_scaled), axis=1)
x_test_scaled  = np.concatenate((x_recv_test_scaled,  x_synd_test_scaled),  axis=1)
print(f"x_train_scaled: {x_train_scaled[:2]}")
print(f"y_train_scaled: {y_train_scaled[:2]}")
print(f"x_test_scaled: {x_test_scaled[:2]}")
print(f"y_test_scaled: {y_test_scaled[:2]}")

class UnifiedCodeRegressor(nn.Module):
    def __init__(self, code_dim=15, synd_dim=4, hidden_dim=512, output_dim=11):
        super(UnifiedCodeRegressor, self).__init__()
        # Layers for codeword
        self.fc_code_1 = nn.Linear(code_dim, hidden_dim)
        self.fc_code_2 = nn.Linear(hidden_dim, hidden_dim)

        # Layers for syndrome
        self.fc_synd_1 = nn.Linear(synd_dim, hidden_dim // 2)
        self.fc_synd_2 = nn.Linear(hidden_dim // 2, hidden_dim // 2)

        # Fusion and output layers
        self.fc_fuse_1 = nn.Linear(hidden_dim + hidden_dim // 2, hidden_dim)
        self.fc_fuse_2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, output_dim)

        # Activations
        self.lrelu = nn.LeakyReLU()
        self.tanh = nn.Tanh()

    def forward(self, x):
        # Split input
        x_code = x[:, :15]
        x_synd = x[:, 15:]

        # Code path
        h_code = self.lrelu(self.fc_code_1(x_code))
        h_code = self.lrelu(self.fc_code_2(h_code))

        # Syndrome path
        h_synd = self.tanh(self.fc_synd_1(x_synd))
        h_synd = self.tanh(self.fc_synd_2(h_synd))

        # Fuse and decode
        h = torch.cat([h_code, h_synd], dim=1)
        h = self.lrelu(self.fc_fuse_1(h))
        h = self.lrelu(self.fc_fuse_2(h))
        out = self.fc_out(h)
        return out
    
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
train_dataset = TensorDataset(torch.tensor(x_train_scaled, dtype=torch.float32),
                              torch.tensor(y_train_scaled, dtype=torch.float32))
test_dataset = TensorDataset(torch.tensor(x_test_scaled, dtype=torch.float32),
                             torch.tensor(y_test_scaled, dtype=torch.float32))
train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)

model = UnifiedCodeRegressor(15, 4, 512, 11).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
epochs = 500

for epoch in range(epochs):
    model.train()
    total_loss = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        outputs = model(xb)
        loss = criterion(outputs, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    if (epoch+1) % 10 == 0 or epoch == 0:
        print(f"Epoch {epoch+1}/{epochs}, Train Loss={total_loss/len(train_loader):.6f}")
model.eval()
ber_results, fer_results = [], []
vars_unique = sorted(final_dataset["var"].unique())

for var in vars_unique:
    df_var = final_dataset[final_dataset["var"] == var]
    x_var = df_var[x_cols].values
    y_true = df_var[y_cols].values
    x__rev_var_scaled = scaler_recv.fit_transform(x_var[:, :15])
    x_synd_var_scaled = scaler_synd.fit_transform(x_var[:, 15:])
    x_var_scaled = np.concatenate((x__rev_var_scaled, x_synd_var_scaled), axis=1)
    with torch.no_grad():
        preds_scaled = model(torch.tensor(x_var_scaled, dtype=torch.float32).to(device)).cpu().numpy()
    preds = scaler_y.inverse_transform(preds_scaled)
    preds_bin = (preds > 0).astype(int)
    y_true_bin = (y_true > 0).astype(int)
    bit_errors = np.sum(preds_bin != y_true_bin)
    ber = bit_errors / y_true_bin.size
    frame_errors = np.sum(np.any(preds_bin != y_true_bin, axis=1))
    fer = frame_errors / y_true_bin.shape[0]
    ber_results.append(ber)
    fer_results.append(fer)
    print(f"Var={var:.3f} | BER={ber:.6f}, FER={fer:.6f}")

# ================================
# Save Predicted vs Original CSV
# ================================

all_original = []
all_predicted = []
all_bit_errors = []
all_correct = []
all_variances = []

for var in vars_unique:
    df_var = final_dataset[final_dataset["var"] == var]
    x_var = df_var[x_cols].values
    y_true = df_var[y_cols].values

    # Scale using the SAME scalers
    x_recv_scaled = scaler_recv.transform(x_var[:, :15])
    x_synd_scaled = scaler_synd.transform(x_var[:, 15:])
    x_var_scaled = np.concatenate((x_recv_scaled, x_synd_scaled), axis=1)

    # Predict
    with torch.no_grad():
        preds_scaled = model(torch.tensor(x_var_scaled, dtype=torch.float32).to(device)).cpu().numpy()
    preds = scaler_y.inverse_transform(preds_scaled)

    preds_bin = (preds > 0).astype(int)
    y_true_bin = (y_true > 0).astype(int)

    # Compute bit errors for each sample
    bit_errors = np.sum(preds_bin != y_true_bin, axis=1)
    correct_flags = (bit_errors == 0).astype(int)

    # Store all rows
    all_original.extend(["".join(map(str, row)) for row in y_true_bin])
    all_predicted.extend(["".join(map(str, row)) for row in preds_bin])
    all_bit_errors.extend(bit_errors)
    all_correct.extend(correct_flags)
    all_variances.extend([var] * len(bit_errors))

# Build dataframe
df_results = pd.DataFrame({
    "Original_Codeword": all_original,
    "Predicted_Codeword": all_predicted,
    "Bit_Errors": all_bit_errors,
    "Correct(1)/Wrong(0)": all_correct,
    "Variance": all_variances
})

df_results.to_csv("Hamming_predictions_vs_original.csv", index=False)
print("\nCSV file 'Hamming_predictions_vs_original.csv' created successfully.")
