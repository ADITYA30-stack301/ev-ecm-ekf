import numpy as np
import pandas as pd
def predict_state(soc,v1,current,dt,rated_capacity,R1,tau):
    soc_pred = soc + (dt*current) /(3600* rated_capacity)
    v1_pred = v1 * np.exp(-dt/tau) + current * R1 * (1 - np.exp(-dt / tau))
    return soc_pred , v1_pred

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

R_noise = 0.0001  # variance in V^2, corresponds to ~10mV standard deviation
P_initial = np.array([
    [25.0, 0.0],
    [0.0, 0.0001]
])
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

soc_current = 50.0
v1_current = -0.0164
P_current = P_initial
dst = pd.read_excel("11_05_2015_SP20-2_DST_50SOC.xls", sheet_name="Channel_1-008")

test_window = dst[(dst["Test_Time(s)"] >= 20870) & (dst["Test_Time(s)"] <= 21050)].copy()
test_window = test_window.reset_index(drop=True)

t_test = test_window["Test_Time(s)"].values
t_test = t_test - t_test[0]
current_test = test_window["Current(A)"].values
voltage_actual = test_window["Voltage(V)"].values

rated_capacity = 2.0
R0 = 0.0703
R1_val = 0.0164
tau_val = 46.268
ocv_points = pd.read_csv("ocv_soc_points.csv")
ocv_discharge = ocv_points[ocv_points["Step_Index"].isin([4, 6, 8])]
ocv_discharge = ocv_discharge.sort_values("soc_discharge")

def soc_to_voltage_ocv(soc):
    return np.interp(soc, ocv_discharge["soc_discharge"], ocv_discharge["Voltage(V)"])

current_input = current_test[1]
dt_input = t_test[1] - t_test[0]

soc_pred, v1_pred = predict_state(soc_current, v1_current, current_input, dt_input, rated_capacity, R1_val, tau_val)

P_pred = P_current  # simplified for now - we'll add proper P prediction next

soc_updated, v1_updated, P_updated = measurement_update(
    soc_pred, v1_pred, P_pred, voltage_actual[1], current_input, R0, soc_to_voltage_ocv, R_noise
)

print(f"Predicted SoC (open-loop): {soc_pred:.4f}")
print(f"Updated SoC (after measurement): {soc_updated:.4f}")
print(f"Predicted V1: {v1_pred:.4f}")
print(f"Updated V1: {v1_updated:.4f}")


def compute_F(dt, tau):
    dSoC_dSoC = 1.0
    dSoC_dV1 = 0.0
    dV1_dSoC = 0.0
    dV1_dV1 = np.exp(-dt / tau)

    F = np.array([
        [dSoC_dSoC, dSoC_dV1],
        [dV1_dSoC, dV1_dV1]
    ])
    return F

Q_noise = np.array([
    [0.01, 0.0],
    [0.0, 0.000001]
])

def predict_step(soc, v1, P, current, dt, rated_capacity, R1, tau, Q_noise):
    soc_pred, v1_pred = predict_state(soc, v1, current, dt, rated_capacity, R1, tau)
    F = compute_F(dt, tau)
    P_pred = F @ P @ F.T + Q_noise

    return soc_pred, v1_pred, P_pred


soc_ekf = 50.0
v1_ekf = -0.0164
P_ekf = P_initial

soc_track = [soc_ekf]

for i in range(1, len(t_test)):
    dt = t_test[i] - t_test[i - 1]

    soc_pred, v1_pred, P_pred = predict_step(soc_ekf, v1_ekf, P_ekf, current_test[i], dt, rated_capacity, R1_val,
                                             tau_val, Q_noise)

    soc_ekf, v1_ekf, P_ekf = measurement_update(soc_pred, v1_pred, P_pred, voltage_actual[i], current_test[i], R0,
                                                soc_to_voltage_ocv, R_noise)

    soc_track.append(soc_ekf)

for i, s in enumerate(soc_track):
    print(f"Step {i}: SoC = {s:.4f}")


soc_openloop = 50.0
v1_openloop = -0.0164
openloop_track = [soc_openloop]

for i in range(1, len(t_test)):
    dt = t_test[i] - t_test[i - 1]
    soc_openloop, v1_openloop = predict_state(soc_openloop, v1_openloop, current_test[i], dt, rated_capacity, R1_val, tau_val)
    openloop_track.append(soc_openloop)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.figure()
plt.plot(t_test, openloop_track, label="Open-loop (Coulomb counting only)", linestyle="--")
plt.plot(t_test, soc_track, label="EKF (Coulomb counting + OCV correction)", marker="o")
plt.xlabel("Time (s)")
plt.ylabel("SoC (%)")
plt.title("EKF vs Open-Loop SoC Estimate")
plt.legend()
plt.grid(True)
plt.savefig("ekf_vs_openloop.png")
print("Saved!")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

soc_sim = 50.0
v1_sim = -0.0164

predicted_voltages = []

for i in range(len(t_test)):
    if i == 0:
        v_pred = predict_voltage(soc_sim, v1_sim, current_test[i], R0, soc_to_voltage_ocv)
    else:
        dt = t_test[i] - t_test[i - 1]
        soc_sim, v1_sim = predict_state(soc_sim, v1_sim, current_test[i], dt, rated_capacity, R1_val, tau_val)
        v_pred = predict_voltage(soc_sim, v1_sim, current_test[i], R0, soc_to_voltage_ocv)

    predicted_voltages.append(v_pred)
plt.figure()
plt.plot(t_test, voltage_actual, label="Measured voltage", marker="o")
plt.plot(t_test, predicted_voltages, label="ECM-predicted voltage", marker="o")
plt.xlabel("Time (s)")
plt.ylabel("Voltage (V)")
plt.title("Measured vs ECM-Predicted Terminal Voltage")
plt.legend()
plt.grid(True)
plt.savefig("measured_vs_predicted_voltage.png")
print("Saved!")

