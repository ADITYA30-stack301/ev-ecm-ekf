import numpy as np

def predict_next_state(soc, v1, current, dt, rated_capacity, R1, tau):
    soc_next = soc + (dt * current) / (3600 * rated_capacity) * 100
    v1_next = v1 * np.exp(-dt / tau) + current * R1 * (1 - np.exp(-dt / tau))
    return soc_next, v1_next

rated_capacity = 2.0
R0 = 0.0703
R1_val = 0.0164
tau_val = 46.268

soc_test = 50.0
v1_test = 0.0

dt_fixed = 10.0  # simulate 10-second steps
for i in range(17):  # roughly matching your ~170s window
    current_here = 0.0
    soc_test, v1_test = predict_next_state(soc_test, v1_test, current_here, dt_fixed, rated_capacity, R1_val, tau_val)

print(f"Final SoC: {soc_test:.4f}")
print(f"Final V1: {v1_test:.4f}")

soc_test2 = 50.0
v1_test2 = 0.0

dt_fixed = 10.0
for i in range(17):
    current_here = -1.0  # simulate a steady -1A discharge
    soc_test2, v1_test2 = predict_next_state(soc_test2, v1_test2, current_here, dt_fixed, rated_capacity, R1_val, tau_val)
    print(f"Step {i}: SoC={soc_test2:.4f}, V1={v1_test2:.4f}")


import pandas as pd

ocv_points = pd.read_csv("ocv_soc_points.csv")
ocv_discharge = ocv_points[ocv_points["Step_Index"].isin([4, 6, 8])]
ocv_discharge = ocv_discharge.sort_values("soc_discharge")

def soc_to_voltage_ocv(soc):
    return np.interp(soc, ocv_discharge["soc_discharge"], ocv_discharge["Voltage(V)"])

def predict_voltage(soc, v1, current, R0):
    v_ocv = soc_to_voltage_ocv(soc)
    v_terminal_pred = v_ocv - current * R0 - v1
    return v_terminal_pred

dst = pd.read_excel("11_05_2015_SP20-2_DST_50SOC.xls", sheet_name="Channel_1-008")
test_window = dst[(dst["Test_Time(s)"] >= 20870) & (dst["Test_Time(s)"] <= 21050)].copy()
test_window = test_window.reset_index(drop=True)

t_test = test_window["Test_Time(s)"].values
t_test = t_test - t_test[0]
current_test = test_window["Current(A)"].values
voltage_actual = test_window["Voltage(V)"].values

print(test_window[["Test_Time(s)", "Current(A)", "Voltage(V)"]].head())

soc_sim = 50 # starting guess - you don't know true SoC exactly, this is an assumption
v1_sim = -0.0164  # start at steady-state from the prior discharge, not 0

predicted_voltages = []
soc_track = []

for i in range(len(t_test)):
    if i == 0:
        v_pred = predict_voltage(soc_sim, v1_sim, current_test[i], R0)
    else:
        dt = t_test[i] - t_test[i - 1]
        soc_sim, v1_sim = predict_next_state(soc_sim, v1_sim, current_test[i], dt, rated_capacity, R1_val, tau_val)
        v_pred = predict_voltage(soc_sim, v1_sim, current_test[i], R0)

    predicted_voltages.append(v_pred)
    soc_track.append(soc_sim)

comparison = pd.DataFrame({
    "Test_Time(s)": t_test,
    "Current(A)": current_test,
    "Voltage_actual": voltage_actual,
    "Voltage_predicted": predicted_voltages
})
print(comparison)

