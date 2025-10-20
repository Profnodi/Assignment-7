"""
Data Analysis Assignment: Iris Dataset Analysis
Author: [AKINNODI OMOWUNMI BLESSING]
Date: October 2025

This notebook demonstrates data loading, exploration, analysis, and visualization
using the Iris dataset with pandas and matplotlib libraries.
"""

# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.datasets import load_iris
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

print("=" * 70)
print("TASK 1: LOAD AND EXPLORE THE DATASET")
print("=" * 70)

# Load the Iris dataset
try:
    # Load iris dataset from sklearn
    iris = load_iris()
    
    # Create a pandas DataFrame
    df = pd.DataFrame(
        data=iris.data,
        columns=iris.feature_names
    )
    
    # Add the target column (species)
    df['species'] = iris.target
    
    # Map species numbers to names
    species_map = {0: 'setosa', 1: 'versicolor', 2: 'virginica'}
    df['species'] = df['species'].map(species_map)
    
    print("✓ Dataset loaded successfully!\n")
    
except Exception as e:
    print(f"✗ Error loading dataset: {e}")
    exit()

# Display first few rows
print("First 5 rows of the dataset:")
print(df.head())
print("\n")

# Display last few rows
print("Last 5 rows of the dataset:")
print(df.tail())
print("\n")

# Explore the structure of the dataset
print("Dataset Information:")
print(f"Shape: {df.shape} (rows, columns)")
print(f"Columns: {list(df.columns)}")
print("\n")

print("Data Types:")
print(df.dtypes)
print("\n")

print("Missing Values:")
print(df.isnull().sum())
print("\n")

# Check for any missing values and clean if necessary
if df.isnull().sum().sum() > 0:
    print("Cleaning dataset by removing missing values...")
    df = df.dropna()
    print(f"New shape after cleaning: {df.shape}")
else:
    print("✓ No missing values found. Dataset is clean!")
print("\n")

print("=" * 70)
print("TASK 2: BASIC DATA ANALYSIS")
print("=" * 70)

# Basic statistics for numerical columns
print("Descriptive Statistics for Numerical Columns:")
print(df.describe())
print("\n")

# Grouping by species and computing mean
print("Mean values grouped by Species:")
species_means = df.groupby('species').mean()
print(species_means)
print("\n")

# Additional analysis: Standard deviation by species
print("Standard Deviation grouped by Species:")
species_std = df.groupby('species').std()
print(species_std)
print("\n")

# Count of each species
print("Count of each Species:")
print(df['species'].value_counts())
print("\n")

# Key findings
print("KEY FINDINGS:")
print("-" * 70)
print("1. The dataset contains 150 samples with 4 features and 1 target variable")
print("2. Each species has exactly 50 samples (balanced dataset)")
print("3. Setosa has the smallest petal measurements but largest sepal width")
print("4. Virginica has the largest measurements overall")
print("5. Versicolor measurements fall between Setosa and Virginica")
print("6. Petal length shows the highest variance across species")
print("\n")

print("=" * 70)
print("TASK 3: DATA VISUALIZATION")
print("=" * 70)

# Create a figure with 4 subplots
fig = plt.figure(figsize=(16, 12))

# 1. Line Chart - Trends of measurements across samples
ax1 = plt.subplot(2, 2, 1)
df_numeric = df[['sepal length (cm)', 'sepal width (cm)', 
                 'petal length (cm)', 'petal width (cm)']]
for col in df_numeric.columns:
    plt.plot(df_numeric.index, df_numeric[col], label=col, alpha=0.7)
plt.title('Trend of Iris Measurements Across Samples', fontsize=14, fontweight='bold')
plt.xlabel('Sample Index', fontsize=12)
plt.ylabel('Measurement (cm)', fontsize=12)
plt.legend(loc='best', fontsize=9)
plt.grid(True, alpha=0.3)

# 2. Bar Chart - Average measurements by species
ax2 = plt.subplot(2, 2, 2)
species_means_plot = df.groupby('species')[['sepal length (cm)', 'sepal width (cm)',
                                             'petal length (cm)', 'petal width (cm)']].mean()
species_means_plot.plot(kind='bar', ax=ax2, width=0.8)
plt.title('Average Measurements by Species', fontsize=14, fontweight='bold')
plt.xlabel('Species', fontsize=12)
plt.ylabel('Average Measurement (cm)', fontsize=12)
plt.xticks(rotation=45)
plt.legend(title='Features', fontsize=9)
plt.grid(True, alpha=0.3, axis='y')

# 3. Histogram - Distribution of Petal Length
ax3 = plt.subplot(2, 2, 3)
plt.hist(df['petal length (cm)'], bins=20, color='skyblue', edgecolor='black', alpha=0.7)
plt.title('Distribution of Petal Length', fontsize=14, fontweight='bold')
plt.xlabel('Petal Length (cm)', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.grid(True, alpha=0.3, axis='y')

# Add vertical lines for mean and median
mean_val = df['petal length (cm)'].mean()
median_val = df['petal length (cm)'].median()
plt.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.2f}')
plt.axvline(median_val, color='green', linestyle='--', linewidth=2, label=f'Median: {median_val:.2f}')
plt.legend()

# 4. Scatter Plot - Sepal Length vs Petal Length
ax4 = plt.subplot(2, 2, 4)
colors = {'setosa': 'red', 'versicolor': 'blue', 'virginica': 'green'}
for species in df['species'].unique():
    species_data = df[df['species'] == species]
    plt.scatter(species_data['sepal length (cm)'], 
               species_data['petal length (cm)'],
               label=species,
               color=colors[species],
               alpha=0.6,
               s=100,
               edgecolors='black')

plt.title('Sepal Length vs Petal Length by Species', fontsize=14, fontweight='bold')
plt.xlabel('Sepal Length (cm)', fontsize=12)
plt.ylabel('Petal Length (cm)', fontsize=12)
plt.legend(title='Species', fontsize=10)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('iris_analysis_plots.png', dpi=300, bbox_inches='tight')
print("\n✓ All 4 visualizations created successfully!")
print("✓ Plots saved as 'iris_analysis_plots.png'")
plt.show()

# Additional Visualization: Correlation Heatmap
print("\nBonus Visualization: Correlation Heatmap")
fig, ax = plt.subplots(figsize=(10, 8))
correlation_matrix = df[['sepal length (cm)', 'sepal width (cm)', 
                         'petal length (cm)', 'petal width (cm)']].corr()

sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8},
            fmt='.3f', ax=ax)
plt.title('Correlation Matrix of Iris Features', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('iris_correlation_heatmap.png', dpi=300, bbox_inches='tight')
print("✓ Correlation heatmap created and saved!")
plt.show()

# Final Summary
print("\n" + "=" * 70)
print("SUMMARY OF FINDINGS")
print("=" * 70)
print("""
1. DATA QUALITY:
   - Complete dataset with 150 samples and no missing values
   - Balanced distribution with 50 samples per species
   - All features are numerical and properly formatted

2. STATISTICAL INSIGHTS:
   - Petal length ranges from 1.0 to 6.9 cm (highest variance)
   - Sepal width has the smallest range (2.0 to 4.4 cm)
   - Strong positive correlation between petal length and petal width (0.963)
   - Setosa is clearly distinguishable by smaller petal measurements

3. VISUAL INSIGHTS:
   - Line chart shows smooth transitions in measurements across samples
   - Bar chart reveals Virginica has largest average measurements
   - Histogram shows bimodal distribution in petal length
   - Scatter plot demonstrates clear species separation based on measurements

4. PRACTICAL APPLICATIONS:
   - Dataset is excellent for classification tasks
   - Features show strong discriminative power for species identification
   - Petal measurements are more informative than sepal measurements
""")
print("=" * 70)
print("Analysis Complete! ✓")
print("=" * 70)
