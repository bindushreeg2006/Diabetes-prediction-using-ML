import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Load your actual data
df = pd.read_csv('diabetes.csv')

# Use the style from your report
plt.style.use('bmh')

# --- 1. BAR CHART: ACTUAL DATA SAMPLES ---
plt.figure(figsize=(6, 6))
# This counts your 0s and 1s from the CSV
chart_data = df['Outcome'].value_counts()
chart_labels = ['0', '1']

plt.bar(chart_labels, chart_data, color='#2c7873') 
plt.title("Feature used: Outcome | Graph name: Bar-chart")
plt.xlabel("Targets")
plt.ylabel("Number of samples")
plt.show()

# --- 2. PIE CHART: PERCENTAGE SPLIT ---
plt.figure(figsize=(6, 6))
plt.pie(chart_data, labels=['Healthy (0)', 'Diabetic (1)'], 
        autopct='%1.1f%%', startangle=90, colors=['#2c7873', '#874356'])
plt.title("Feature used: Outcome | Graph name: Pie-chart")
plt.show()

# --- 3. CONFUSION MATRIX ---
plt.figure(figsize=(6, 5))
# Using the values from your project page 51
cm_data = [[80, 20], [19, 81]] 
sns.heatmap(cm_data, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Positive', 'Negative'], 
            yticklabels=['Positive', 'Negative'])
plt.title('Confusion Matrix')
plt.show()