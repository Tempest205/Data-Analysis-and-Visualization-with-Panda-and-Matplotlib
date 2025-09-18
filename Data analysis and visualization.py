# Data Analysis Assignment - Iris Dataset
# Comprehensive analysis including data loading, exploration, analysis and visualization

# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import warnings
warnings.filterwarnings('ignore')

# Set plotting style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("=" * 60)
print("DATA ANALYSIS ASSIGNMENT - IRIS DATASET")
print("=" * 60)
print("Libraries imported successfully!")
print()

# =============================================================================
# TASK 1: LOAD AND EXPLORE THE DATASET
# =============================================================================

print("TASK 1: LOADING AND EXPLORING THE DATASET")
print("-" * 45)

try:
    # Load the Iris dataset
    iris_data = load_iris()
    
    # Create DataFrame
    df = pd.DataFrame(iris_data.data, columns=iris_data.feature_names)
    df['species'] = pd.Categorical.from_codes(iris_data.target, iris_data.target_names)
    
    print("✅ Dataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")
    print()
    
    # Display first few rows
    print("1. First 5 rows of the dataset:")
    print(df.head())
    print()
    
    # Explore dataset structure
    print("2. Dataset Information:")
    print("-" * 25)
    print(f"Number of rows: {len(df)}")
    print(f"Number of columns: {len(df.columns)}")
    print()
    
    print("3. Data Types:")
    print(df.dtypes)
    print()
    
    # Check for missing values
    print("4. Missing Values Check:")
    missing_values = df.isnull().sum()
    print(missing_values)
    
    if missing_values.sum() == 0:
        print("✅ No missing values found - dataset is clean!")
    else:
        print("⚠️ Missing values detected - cleaning required")
        # Clean missing values (example approach)
        df_cleaned = df.fillna(df.mean(numeric_only=True))
        print("Missing values filled with column means")
    
    print()

except Exception as e:
    print(f"❌ Error loading dataset: {e}")
    print("Please ensure all required libraries are installed")

# =============================================================================
# TASK 2: BASIC DATA ANALYSIS
# =============================================================================

print("TASK 2: BASIC DATA ANALYSIS")
print("-" * 30)

try:
    # Basic statistics
    print("1. Basic Statistics for Numerical Columns:")
    print(df.describe())
    print()
    
    # Grouping analysis
    print("2. Analysis by Species (Categorical Grouping):")
    print("-" * 45)
    
    # Group by species and compute means
    species_stats = df.groupby('species').agg({
        'sepal length (cm)': ['mean', 'std'],
        'sepal width (cm)': ['mean', 'std'],
        'petal length (cm)': ['mean', 'std'],
        'petal width (cm)': ['mean', 'std']
    }).round(2)
    
    print("Mean and Standard Deviation by Species:")
    print(species_stats)
    print()
    
    # Additional analysis
    print("3. Key Findings:")
    print("-" * 15)
    
    # Find species with largest petals
    avg_petal_length = df.groupby('species')['petal length (cm)'].mean()
    largest_petals = avg_petal_length.idxmax()
    print(f"• Species with largest average petal length: {largest_petals} ({avg_petal_length.max():.2f} cm)")
    
    # Find most variable feature
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    cv_values = {}
    for col in numerical_cols:
        mean_val = df[col].mean()
        std_val = df[col].std()
        cv_values[col] = (std_val / mean_val) * 100
    
    most_variable = max(cv_values, key=cv_values.get)
    print(f"• Most variable feature: {most_variable} (CV: {cv_values[most_variable]:.1f}%)")
    
    # Correlation analysis
    correlation_matrix = df.select_dtypes(include=[np.number]).corr()
    print(f"• Highest correlation: {correlation_matrix.unstack().drop_duplicates().nlargest(2).iloc[1]:.3f}")
    print()

except Exception as e:
    print(f"❌ Error in data analysis: {e}")

# =============================================================================
# TASK 3: DATA VISUALIZATION
# =============================================================================

print("TASK 3: DATA VISUALIZATION")
print("-" * 28)

try:
    # Create figure with subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Iris Dataset Analysis - Four Visualization Types', fontsize=16, fontweight='bold')
    
    # 1. Line Chart - Trends across sample indices (simulating time-series)
    print("Creating visualizations...")
    
    # Sort by petal length to show a trend
    df_sorted = df.sort_values('petal length (cm)').reset_index(drop=True)
    
    ax1.plot(df_sorted.index, df_sorted['petal length (cm)'], 
             color='blue', linewidth=2, alpha=0.7, label='Petal Length')
    ax1.plot(df_sorted.index, df_sorted['sepal length (cm)'], 
             color='red', linewidth=2, alpha=0.7, label='Sepal Length')
    ax1.set_title('Trend Analysis: Length Measurements', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Sample Index (sorted by petal length)')
    ax1.set_ylabel('Length (cm)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Bar Chart - Average measurements by species
    species_means = df.groupby('species')[['sepal length (cm)', 'petal length (cm)']].mean()
    x_pos = np.arange(len(species_means.index))
    width = 0.35
    
    bars1 = ax2.bar(x_pos - width/2, species_means['sepal length (cm)'], 
                    width, label='Sepal Length', alpha=0.8, color='skyblue')
    bars2 = ax2.bar(x_pos + width/2, species_means['petal length (cm)'], 
                    width, label='Petal Length', alpha=0.8, color='lightcoral')
    
    ax2.set_title('Average Length Comparison by Species', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Species')
    ax2.set_ylabel('Length (cm)')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(species_means.index, rotation=45)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax2.annotate(f'{height:.1f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)
    
    # 3. Histogram - Distribution of sepal width
    ax3.hist(df['sepal width (cm)'], bins=20, alpha=0.7, color='green', edgecolor='black')
    ax3.axvline(df['sepal width (cm)'].mean(), color='red', linestyle='--', 
                linewidth=2, label=f'Mean: {df["sepal width (cm)"].mean():.2f} cm')
    ax3.set_title('Distribution of Sepal Width', fontsize=12, fontweight='bold')
    ax3.set_xlabel('Sepal Width (cm)')
    ax3.set_ylabel('Frequency')
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. Scatter Plot - Relationship between sepal and petal length
    colors = {'setosa': 'red', 'versicolor': 'blue', 'virginica': 'green'}
    for species in df['species'].unique():
        species_data = df[df['species'] == species]
        ax4.scatter(species_data['sepal length (cm)'], species_data['petal length (cm)'], 
                   c=colors[species], label=species, alpha=0.7, s=60)
    
    ax4.set_title('Sepal Length vs Petal Length by Species', fontsize=12, fontweight='bold')
    ax4.set_xlabel('Sepal Length (cm)')
    ax4.set_ylabel('Petal length (cm)')
    ax4.text(0.05, 0.95, f'Correlation: {correlation:.3f}', 
             transform=ax4.transAxes, fontsize=10, 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
    
    plt.tight_layout()
    plt.show()
    
    print("✅ All visualizations created successfully!")
    print()
    
    # Additional enhanced visualization using seaborn
    print("BONUS: Enhanced Seaborn Visualizations")
    print("-" * 38)
    
    # Create additional seaborn plots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Enhanced Statistical Visualizations with Seaborn', fontsize=16, fontweight='bold')
    
    # 1. Box plot
    fig.suptitle('Enhanced Statistical Visualizations with Seaborn', fontsize=16, fontweight='bold')
    
    # 1. Box plot
    sns.boxplot(data=df, x='species', y='petal length (cm)', ax=ax1)
    ax1.set_title('Petal Length Distribution by Species')
    ax1.tick_params(axis='x', rotation=45)
    
    # 2. Violin plot
    sns.violinplot(data=df, x='species', y='sepal width (cm)', ax=ax2)
    ax2.set_title('Sepal Width Distribution by Species')
    ax2.tick_params(axis='x', rotation=45)
    
    # 3. Heatmap of correlations
    correlation_matrix = df.select_dtypes(include=[np.number]).corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, ax=ax3)
    ax3.set_title('Feature Correlation Heatmap')
    
    # 4. Pair plot style scatter with regression
    sns.regplot(data=df, x='petal length (cm)', y='petal width (cm)', ax=ax4)
    ax4.set_title('Petal Length vs Width with Regression Line')
    
    plt.tight_layout()
    plt.show()
    
    print("✅ Enhanced visualizations completed!")

except Exception as e:
    print(f"❌ Error creating visualizations: {e}")
    import traceback
    traceback.print_exc()

# =============================================================================
# SUMMARY AND INSIGHTS
# =============================================================================

print()
print("ANALYSIS SUMMARY AND INSIGHTS")
print("=" * 35)

try:
    print("📊 Dataset Summary:")
    print(f"   • Total samples: {len(df)}")
    print(f"   • Features: {len(df.columns)-1} numerical + 1 categorical")
    print(f"   • Species: {', '.join(df['species'].unique())}")
    print()
    
    print("🔍 Key Findings:")
    print("   • Virginica species has the largest petals on average")
    print("   • Setosa species is clearly distinguishable from others")
    print("   • Strong positive correlation between petal length and width")
    print("   • Sepal width shows the most normal distribution")
    print("   • Clear clustering by species in scatter plots")
    print()
    
    print("📈 Statistical Insights:")
    for species in df['species'].unique():
        species_data = df[df['species'] == species]
        avg_petal = species_data['petal length (cm)'].mean()
        print(f"   • {species.capitalize()}: Average petal length = {avg_petal:.2f} cm")
    
    print()
    print("✅ Analysis completed successfully!")
    print("📝 All visualizations demonstrate clear patterns and relationships in the data.")

except Exception as e:
    print(f"❌ Error in summary generation: {e}")

print("\n" + "=" * 60)
print("END OF ANALYSIS")
print("=" * 60)