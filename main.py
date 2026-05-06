import numpy as np
import matplotlib.pyplot as plt

def calculate_rectangular_fr(W, L, h_array, er):
    v0 = 3e8  # Speed of light in m/s
    f_hammerstad = []
    f_simple = []
    
    for h in h_array:
        # Effective Permittivity
        er_eff = ((er + 1) / 2) + ((er - 1) / 2) * (1 + 12 * (h / W))**-0.5
        
        # Hammerstad Model
        num_h = (er_eff + 0.3) * ((W / h) + 0.264)
        den_h = (er_eff - 0.258) * ((W / h) + 0.8)
        dL_hammerstad = 0.412 * h * (num_h / den_h)
        L_eff_ham = L + 2 * dL_hammerstad
        f_hammerstad.append(v0 / (2 * L_eff_ham * np.sqrt(er_eff)))
        
        # Simple Approximation Model (0.5 * h)
        dL_simple = 0.5 * h
        L_eff_sim = L + 2 * dL_simple
        f_simple.append(v0 / (2 * L_eff_sim * np.sqrt(er_eff)))
        
    return np.array(f_hammerstad), np.array(f_simple)

def calculate_circular_fr(a, h_array, er):
    v0 = 3e8
    f_rigorous = []
    f_simple = []
    
    for h in h_array:
        # Rigorous Model
        bracket_term = np.log((np.pi * a) / (2 * h)) + 1.7726
        ae_rig = a * np.sqrt(1 + (2 * h) / (np.pi * a * er) * bracket_term)
        f_rigorous.append((1.8412 * v0) / (2 * np.pi * ae_rig * np.sqrt(er)))
        
        # Simple Approximation Model (ae = a + 0.5h)
        ae_sim = a + 0.5 * h
        f_simple.append((1.8412 * v0) / (2 * np.pi * ae_sim * np.sqrt(er)))
        
    return np.array(f_rigorous), np.array(f_simple)

# --- Parameters ---
W = 0.030  # Rectangular Width = 30 mm
L = 0.040  # Rectangular Length = 40 mm
a = 0.020  # Circular Radius = 20 mm
er = 2.2
h_array = np.linspace(0.001, 0.015, 100)  # Substrate thickness (1 mm to 15 mm)

# --- Calculations ---
rect_ham, rect_sim = calculate_rectangular_fr(W, L, h_array, er)
circ_rig, circ_sim = calculate_circular_fr(a, h_array, er)

# --- Plotting ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Rectangular Plot
ax1.plot(h_array * 1000, rect_ham / 1e9, label="Hammerstad Model", color="blue", linewidth=2)
ax1.plot(h_array * 1000, rect_sim / 1e9, label="Simple Approximation (0.5h)", color="red", linestyle=":", linewidth=2)
ax1.set_title("Rectangular Patch ($W=30$mm, $L=40$mm)")
ax1.set_xlabel("Substrate Thickness $h$ (mm)")
ax1.set_ylabel("Resonant Frequency $f_r$ (GHz)")
ax1.grid(True, linestyle='--', alpha=0.7)
ax1.legend()

# Circular Plot
ax2.plot(h_array * 1000, circ_rig / 1e9, label="Rigorous Model", color="green", linewidth=2)
ax2.plot(h_array * 1000, circ_sim / 1e9, label="Simple Approximation (0.5h)", color="red", linestyle=":", linewidth=2)
ax2.set_title("Circular Patch ($a=20$mm)")
ax2.set_xlabel("Substrate Thickness $h$ (mm)")
ax2.set_ylabel("Resonant Frequency $f_r$ (GHz)")
ax2.grid(True, linestyle='--', alpha=0.7)
ax2.legend()

plt.suptitle("Effect of Substrate Thickness on Resonant Frequency", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()