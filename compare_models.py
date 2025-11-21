# compare_models.py
import numpy as np
import matplotlib.pyplot as plt

# ==== 1. FULL paths to setting folders (as they exist on your system) ====
BASE_SETTING = "/content/iTransformer/results/NORMAL_FULL_iTransformer_custom_M_ft96_sl48_ll96_pl512_dm8_nh2_el1_dl2048_df1_fctimeF_ebTrue_dttest_projection_0"
IMPROVED_SETTING = "/content/iTransformer/results/IMPROVED_WINDOW_iTransformer_custom_M_ft96_sl48_ll96_pl512_dm8_nh2_el1_dl2048_df1_fctimeF_ebTrue_dttest_projection_0"

# ==== 2. Load accuracy metrics ====
base_metrics = np.load(f"{BASE_SETTING}/metrics.npy")
improved_metrics = np.load(f"{IMPROVED_SETTING}/metrics.npy")

# metrics: [mae, mse, rmse, mape, mspe]
base_mae, base_mse, base_rmse, base_mape, base_mspe = base_metrics
improved_mae, improved_mse, improved_rmse, improved_mape, improved_mspe = improved_metrics

# ==== 3. Fill in runtime & memory metrics from PerformanceTracker output ====
# Replace these with actual values from your terminal logs
base_test_time = 8.9     # seconds
base_test_ram  = 110.0   # MB

improved_test_time = 6.4   # seconds
improved_test_ram  = 85.0  # MB

# ==== 4. Plot accuracy (MSE & MAE) ====
models = ["NORMAL", "IMPROVED"]

mse_values = [base_mse, improved_mse]
mae_values = [base_mae, improved_mae]

x = np.arange(len(models))
width = 0.35

plt.figure()
plt.bar(x - width/2, mse_values, width, label="MSE")
plt.bar(x + width/2, mae_values, width, label="MAE")
plt.xticks(x, models)
plt.ylabel("Error")
plt.title("Accuracy Comparison (Lower is Better)")
plt.legend()
plt.tight_layout()
plt.show()

# ==== 5. Plot test-time speed ====
plt.figure()
plt.bar(models, [base_test_time, improved_test_time])
plt.ylabel("Seconds")
plt.title("Inference Time Comparison")
plt.tight_layout()
plt.show()

# ==== 6. Plot test-time memory usage ====
plt.figure()
plt.bar(models, [base_test_ram, improved_test_ram])
plt.ylabel("RAM Δ (MB)")
plt.title("Memory Usage Comparison")
plt.tight_layout()
plt.show()
