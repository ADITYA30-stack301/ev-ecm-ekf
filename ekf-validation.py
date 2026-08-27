import pandas as pd
import numpy as np
fuds_xl = pd.ExcelFile("11_09_2015_SP20-2_FUDS_50SOC.xls")
print(fuds_xl.sheet_names)

fuds = pd.read_excel("11_09_2015_SP20-2_FUDS_50SOC.xls", sheet_name="Channel_1-008")
print(fuds.columns.tolist())
print(fuds.shape)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.figure()
plt.plot(fuds["Test_Time(s)"], fuds["Current(A)"])
plt.xlabel("Time (s)")
plt.ylabel("Current (A)")
plt.title("FUDS Current Profile (50% SOC start)")
plt.grid(True)
plt.savefig("fuds_current_profile.png")
print("Saved!")

fuds_active = fuds[fuds["Test_Time(s)"] >= 24000].copy()
fuds_active = fuds_active.reset_index(drop=True)

t_fuds = fuds_active["Test_Time(s)"].values
t_fuds = t_fuds - t_fuds[0]
current_fuds = fuds_active["Current(A)"].values
voltage_fuds = fuds_active["Voltage(V)"].values

print(fuds_active.shape)

print(fuds["Test_Time(s)"].max())
end_check = fuds[fuds["Test_Time(s)"] >= fuds["Test_Time(s)"].max() - 500]
print(end_check[["Test_Time(s)", "Current(A)", "Voltage(V)"]])

def predict_state(soc, v1, current, dt, rated_capacity, R1, tau):
    soc_pred = soc + (dt * current) / (3600 * rated_capacity) * 100
    v1_pred = v1 * np.exp(-dt / tau) + current * R1 * (1 - np.exp(-dt / tau))
    return soc_pred, v1_pred

def predict_voltage(soc, v1, current, R0, ocv_lookup_func):
    v_ocv = ocv_lookup_func(soc)
    v_pred = v_ocv - current * R0 - v1
    return v_pred

def ocv_slope(soc, ocv_lookup_func, delta=0.01):
    v_plus = ocv_lookup_func(soc + delta)
    v_minus = ocv_lookup_func(soc - delta)
    slope = (v_plus - v_minus) / (2 * delta)
    return slope

def compute_jacobian(soc, ocv_lookup_func):
    dV_dSoC = ocv_slope(soc, ocv_lookup_func)
    dV_dV1 = -1.0
    H = np.array([[dV_dSoC, dV_dV1]])
    return H

def measurement_update(soc_pred, v1_pred, P_pred, measured_voltage, current, R0, ocv_lookup_func, R_noise):
    v_pred = predict_voltage(soc_pred, v1_pred, current, R0, ocv_lookup_func)
    H = compute_jacobian(soc_pred, ocv_lookup_func)
    innovation = measured_voltage - v_pred

    S = H @ P_pred @ H.T + R_noise
    K = P_pred @ H.T / S

    x_pred = np.array([soc_pred, v1_pred])
    x_updated = x_pred + (K.flatten() * innovation)

    I_mat = np.eye(2)
    P_updated = (I_mat - np.outer(K, H)) @ P_pred

    return x_updated[0], x_updated[1], P_updated

def compute_F(dt, tau):
    F = np.array([
        [1.0, 0.0],
        [0.0, np.exp(-dt / tau)]
    ])
    return F

def predict_step(soc, v1, P, current, dt, rated_capacity, R1, tau, Q_noise):
    soc_pred, v1_pred = predict_state(soc, v1, current, dt, rated_capacity, R1, tau)
    F = compute_F(dt, tau)
    P_pred = F @ P @ F.T + Q_noise
    return soc_pred, v1_pred, P_pred

# ---- OCV lookup ----

ocv_points = pd.read_csv("ocv_soc_points.csv")
ocv_discharge = ocv_points[ocv_points["Step_Index"].isin([4, 6, 8])]
ocv_discharge = ocv_discharge.sort_values("soc_discharge")

def soc_to_voltage_ocv(soc):
    return np.interp(soc, ocv_discharge["soc_discharge"], ocv_discharge["Voltage(V)"])

# ---- Fixed parameters ----

rated_capacity = 2.0
R0 = 0.0703
R1_val = 0.0164
tau_val = 46.268

R_noise = 5.00

P_initial = np.array([
    [25.0, 0.0],
    [0.0, 0.0001]
])

Q_noise = np.array([
    [0.001, 0.0],
    [0.0, 0.000001]
])

# ---- Load FUDS data ----

fuds = pd.read_excel("11_09_2015_SP20-2_FUDS_50SOC.xls", sheet_name="Channel_1-008")
fuds_active = fuds[fuds["Test_Time(s)"] >= 24000].copy()
fuds_active = fuds_active.reset_index(drop=True)

t_fuds = fuds_active["Test_Time(s)"].values
t_fuds = t_fuds - t_fuds[0]
current_fuds = fuds_active["Current(A)"].values
voltage_fuds = fuds_active["Voltage(V)"].values

# ---- Coulomb counting only (baseline) ----

soc_cc_fuds = 50.0
v1_cc_fuds = -0.0164
cc_track = [soc_cc_fuds]

for i in range(1, len(t_fuds)):
    dt = t_fuds[i] - t_fuds[i - 1]
    soc_cc_fuds, v1_cc_fuds = predict_state(soc_cc_fuds, v1_cc_fuds, current_fuds[i], dt, rated_capacity, R1_val, tau_val)
    cc_track.append(soc_cc_fuds)

# ---- Full EKF ----

soc_ekf_fuds = 50.0
v1_ekf_fuds = -0.0164
P_ekf_fuds = P_initial
ekf_track = [soc_ekf_fuds]

for i in range(1, len(t_fuds)):
    dt = t_fuds[i] - t_fuds[i - 1]
    soc_pred, v1_pred, P_pred = predict_step(soc_ekf_fuds, v1_ekf_fuds, P_ekf_fuds, current_fuds[i], dt, rated_capacity, R1_val, tau_val, Q_noise)
    soc_ekf_fuds, v1_ekf_fuds, P_ekf_fuds = measurement_update(soc_pred, v1_pred, P_pred, voltage_fuds[i], current_fuds[i], R0, soc_to_voltage_ocv, R_noise)
    soc_ekf_fuds = np.clip(soc_ekf_fuds, 0.0, 100.0)
    ekf_track.append(soc_ekf_fuds)

print(f"Final Coulomb counting SoC: {cc_track[-1]:.4f}%")
print(f"Final EKF SoC: {ekf_track[-1]:.4f}%")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.figure()
plt.plot(t_fuds, cc_track, label="Coulomb counting")
plt.plot(t_fuds, ekf_track, label="EKF")
plt.xlabel("Time (s)")
plt.ylabel("SoC (%)")
plt.title("EKF vs Coulomb Counting - FUDS")
plt.legend()
plt.grid(True)
plt.savefig("fuds_diagnostic.png")
print("Saved!")

import numpy as np

cc_array = np.array(cc_track)
ekf_array = np.array(ekf_track)

error = ekf_array - cc_array
mae = np.mean(np.abs(error))
rmse = np.sqrt(np.mean(error ** 2))

print(f"MAE (EKF vs Coulomb counting): {mae:.4f}%")
print(f"RMSE (EKF vs Coulomb counting): {rmse:.4f}%")
print(f"Final SoC - Coulomb counting: {cc_track[-1]:.4f}%")
print(f"Final SoC - EKF: {ekf_track[-1]:.4f}%")

