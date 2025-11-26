# Neural Hamming (15,11) Decoder using Deep Learning

This repository implements a **deep-learning–based soft decoder** for the classical **Hamming (15,11)** error-correcting code.  
Instead of relying purely on mathematical syndrome decoding, this project trains a neural model that learns to decode noisy codewords using both:

- the **received noisy 15-bit BPSK codeword**, and  
- the **4-bit computed syndrome**

The model predicts the **original 11 information bits** with high accuracy across multiple channel noise levels.

---

## 🚀 Features

- ✔ Generates all 2¹¹ possible information sequences  
- ✔ Encodes them using the Hamming (15,11) generator matrix  
- ✔ BPSK modulation + AWGN channel simulation  
- ✔ Multiple noise variances (0.5 → 0.05)  
- ✔ Computes noisy syndromes for each received word  
- ✔ Constructs a large dataset by repeating noise patterns  
- ✔ Standardizes features using `StandardScaler`  
- ✔ Trains a unified PyTorch network:
  - Input: 15 noisy values + 4 syndromes  
  - Output: 11 original information bits  
- ✔ Evaluates BER and FER for each noise variance  
- ✔ Saves:
  - `Hamming_data.csv`
  - `Hamming_predictions_vs_original.csv`

---

## 📂 Repository Structure

