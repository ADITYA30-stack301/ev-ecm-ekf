import pandas as pd

xl = pd.ExcelFile("11_05_2015_SP20-2_DST_50SOC.xls")
print(xl.sheet_names)

dst = pd.read_excel("11_05_2015_SP20-2_DST_50SOC.xls", sheet_name="Channel_1-008")
print(dst.columns.tolist())
print(dst.shape)
print(dst.head())

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.figure()
plt.plot(dst["Test_Time(s)"], dst["Current(A)"])
plt.xlabel("Time (s)")
plt.ylabel("Current (A)")
plt.title("DST Current Profile (50% SOC start)")
plt.grid(True)
plt.savefig("dst_current_profile.png")
print("Saved!")

dst_active = dst[dst["Test_Time(s)"] >= 28000].copy()
dst_active = dst_active.reset_index(drop=True)

plt.figure()
plt.plot(dst_active["Test_Time(s)"], dst_active["Current(A)"])
plt.xlabel("Time (s)")
plt.ylabel("Current (A)")
plt.title("DST Active Profile (zoomed)")
plt.grid(True)
plt.savefig("dst_active_zoomed.png")
print("Saved!")

one_cycle = dst_active[(dst_active["Test_Time(s)"] >= 28000) & (dst_active["Test_Time(s)"] <= 28400)]

plt.figure(figsize=(10, 6))
plt.subplot(2, 1, 1)
plt.plot(one_cycle["Test_Time(s)"], one_cycle["Current(A)"])
plt.ylabel("Current (A)")
plt.title("One DST Cycle - Current and Voltage")
plt.grid(True)

plt.subplot(2, 1, 2)
plt.plot(one_cycle["Test_Time(s)"], one_cycle["Voltage(V)"])
plt.xlabel("Time (s)")
plt.ylabel("Voltage (V)")
plt.grid(True)

plt.tight_layout()
plt.savefig("dst_one_cycle.png")
print("Saved!")

#calculating R0
transition = dst_active[(dst_active["Test_Time(s)"] >= 28310) & (dst_active["Test_Time(s)"] <= 28340)]
print(transition[["Test_Time(s)", "Current(A)", "Voltage(V)"]])

before_idx = 246
after_idx = 247

v_before = dst_active.loc[before_idx, "Voltage(V)"]
v_after = dst_active.loc[after_idx, "Voltage(V)"]
i_before = dst_active.loc[before_idx, "Current(A)"]
i_after = dst_active.loc[after_idx, "Current(A)"]

delta_v = v_before - v_after
delta_i = i_after - i_before

R0 = abs(delta_v / delta_i)
print(f"R0 estimated from this transition: {R0:.5f} Ohm")

before_idx2 = 254
after_idx2 = 255

v_before2 = dst_active.loc[before_idx2, "Voltage(V)"]
v_after2 = dst_active.loc[after_idx2, "Voltage(V)"]
i_before2 = dst_active.loc[before_idx2, "Current(A)"]
i_after2 = dst_active.loc[after_idx2, "Current(A)"]

delta_v2 = v_before2 - v_after2
delta_i2 = i_after2 - i_before2

R0_second = abs(delta_v2 / delta_i2)
print(f"R0 from second transition: {R0_second:.5f} Ohm")

before_idx3 = 24
after_idx3 = 25

v_before3 = dst_active.loc[before_idx3, "Voltage(V)"]
v_after3 = dst_active.loc[after_idx3, "Voltage(V)"]
i_before3 = dst_active.loc[before_idx3, "Current(A)"]
i_after3 = dst_active.loc[after_idx3, "Current(A)"]

delta_v3 = v_before3 - v_after3
delta_i3 = i_after3 - i_before3

R0_third = abs(delta_v3 / delta_i3)
print(f"R0 from third transition: {R0_third:.5f} Ohm")

r0_values = [0.07046, 0.07030, 0.07027]
r0_mean = sum(r0_values) / len(r0_values)
print(f"Mean R0: {r0_mean:.5f} Ohm")

relax_window = dst_active[(dst_active["Test_Time(s)"] >= 28324) & (dst_active["Test_Time(s)"] <= 28339)].copy()

t = relax_window["Test_Time(s)"].values - relax_window["Test_Time(s)"].values[0]
v = relax_window["Voltage(V)"].values

from scipy.optimize import curve_fit
import numpy as np



relax_window3 = dst[(dst["Test_Time(s)"] >= 20870) & (dst["Test_Time(s)"] <= 21050)].copy()
print(relax_window3[["Test_Time(s)", "Current(A)", "Voltage(V)"]])

t3 = relax_window3["Test_Time(s)"].values - relax_window3["Test_Time(s)"].values[0]
v3 = relax_window3["Voltage(V)"].values

# skip the first row (that's the R0 jump, not relaxation) - start from row 2083 onward
t3 = t3[1:]
v3 = v3[1:]

v0_guess3 = v3[0]
v_inf_guess3 = v3[-1]
tau_guess3 = (t3[-1] - t3[0]) / 3

def relax_model(t, v_inf, v0, tau):
    return v_inf - (v_inf - v0) * np.exp(-t / tau)

initial_guess3 = [v_inf_guess3, v0_guess3, tau_guess3]
bounds3 = ([3.5, 3.5, 0.1], [4.0, 4.0, 500])

params3, _ = curve_fit(relax_model, t3, v3, p0=initial_guess3, bounds=bounds3)
v_inf_fit3, v0_fit3, tau_fit3 = params3

print(f"V_inf: {v_inf_fit3:.5f} V")
print(f"V0: {v0_fit3:.5f} V")
print(f"Tau: {tau_fit3:.3f} s")

#calculating R1

delta_v_relax = v_inf_fit3 - v0_fit3
I_pulse = 1.0  # magnitude of the current that was flowing before rest began

R1 = delta_v_relax / I_pulse
print(f"R1: {R1:.5f} Ohm")

#calculating C1 now

C1 = tau_fit3 / R1
print(f"C1: {C1:.2f} F")

