# ============================================================================
# MAHATMA EDUCATION SOCIETY'S PILLAI COLLEGE OF ARTS COMMERCE & SCIENCE
# CA 2 PROJECT ON "Used Bikes Dataset Analysis"
# SEMESTER 4 - 2026-27
# ============================================================================

print("=" * 80)
print("MAHATMA EDUCATION SOCIETY'S PILLAI COLLEGE")
print("CA 2 PROJECT ON 'USED BIKES DATASET ANALYSIS'")
print("SEMESTER 4 - 2026-27")
print("=" * 80)

# ============================================================================
# 1. INSTALL REQUIRED LIBRARIES
# ============================================================================
print("\n" + "=" * 80)
print("1. INSTALLING REQUIRED LIBRARIES")
print("=" * 80)

import subprocess
import sys

def install_package(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])

required_packages = ['pandas', 'numpy', 'matplotlib', 'scikit-learn', 'seaborn']

for package in required_packages:
    try:
        __import__(package)
        print(f"✅ {package} is already installed")
    except ImportError:
        print(f"📦 Installing {package}...")
        install_package(package)
        print(f"✅ {package} installed successfully")

# ============================================================================
# 2. IMPORT ALL LIBRARIES
# ============================================================================
print("\n" + "=" * 80)
print("2. IMPORTING LIBRARIES")
print("=" * 80)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

print("✅ All libraries imported successfully!")

# ============================================================================
# 3. LOAD DATASET
# ============================================================================
print("\n" + "=" * 80)
print("3. LOADING DATASET")
print("=" * 80)

import os

# List available CSV files
print("\n📂 Available CSV files in current directory:")
csv_files = [f for f in os.listdir('.') if f.endswith('.csv')]
for i, f in enumerate(csv_files, 1):
    print(f"  {i}. {f}")

if not csv_files:
    print("❌ No CSV files found! Please place 'Used_Bikes.csv' in the same folder.")
    print("Current directory:", os.getcwd())
    input("Press Enter after adding the file, then run again...")
    exit()

# Use first CSV file or ask for name
if len(csv_files) == 1:
    file_name = csv_files[0]
    print(f"\n📄 Using file: {file_name}")
else:
    print("\n📝 Enter the CSV filename (e.g., Used_Bikes.csv):")
    file_name = input("Filename: ").strip()

# Load dataset with multiple encoding attempts
try:
    df = pd.read_csv(file_name)
    print(f"✅ Dataset loaded successfully!")
except:
    print("❌ Trying different encodings...")
    encodings = ['latin1', 'ISO-8859-1', 'utf-8', 'cp1252']
    for encoding in encodings:
        try:
            df = pd.read_csv(file_name, encoding=encoding)
            print(f"✅ Loaded with {encoding} encoding!")
            break
        except:
            continue

print(f"📊 Shape: {df.shape}")
print(f"📋 Total Records: {df.shape[0]}")
print(f"📋 Total Features: {df.shape[1]}")

# ============================================================================
# 4. SHOW DATASET INFO
# ============================================================================
print("\n" + "=" * 80)
print("4. DATASET INFORMATION")
print("=" * 80)

print("\n🔍 First 5 rows of dataset:")
print(df.head())

print("\n📝 Dataset Information:")
print(df.info())

print("\n📊 Statistical Summary:")
print(df.describe())

print("\n🎯 Column Names:")
for i, col in enumerate(df.columns, 1):
    print(f"{i:2d}. {col} (Type: {df[col].dtype})")

# ============================================================================
# 5. DATA CLEANING TECHNIQUES
# ============================================================================
print("\n" + "=" * 80)
print("5. DATA CLEANING TECHNIQUES")
print("=" * 80)

# Create a copy for cleaning
df_clean = df.copy()

# ----------------------------------------------------------------------------
# 5.1 Handling Missing Values
# ----------------------------------------------------------------------------
print("\n📌 5.1 HANDLING MISSING VALUES")
print("-" * 40)

print("Missing values in each column:")
missing_values = df_clean.isnull().sum()
print(missing_values[missing_values > 0])

if missing_values.sum() == 0:
    print("✅ No missing values found!")

# Get column types
numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df_clean.select_dtypes(include=['object']).columns.tolist()

print(f"\n🔢 Numeric columns: {numeric_cols}")
print(f"🏷️ Categorical columns: {categorical_cols}")

# Fill missing values
for col in df_clean.columns:
    if df_clean[col].isnull().sum() > 0:
        missing_count = df_clean[col].isnull().sum()
        if col in numeric_cols:
            # Fill numeric with median
            fill_value = df_clean[col].median()
            df_clean[col].fillna(fill_value, inplace=True)
            print(f"  - {col}: Filled {missing_count} missing values with median: {fill_value:.2f}")
        else:
            # Fill categorical with mode
            if not df_clean[col].mode().empty:
                fill_value = df_clean[col].mode()[0]
            else:
                fill_value = 'Unknown'
            df_clean[col].fillna(fill_value, inplace=True)
            print(f"  - {col}: Filled {missing_count} missing values with mode: '{fill_value}'")

# ----------------------------------------------------------------------------
# 5.2 Handling Duplicate Records
# ----------------------------------------------------------------------------
print("\n📌 5.2 HANDLING DUPLICATE RECORDS")
print("-" * 40)

duplicates = df_clean.duplicated().sum()
print(f"Number of duplicate rows: {duplicates}")
if duplicates > 0:
    df_clean = df_clean.drop_duplicates()
    print(f"Removed {duplicates} duplicate rows")
print(f"Current shape: {df_clean.shape}")

# ----------------------------------------------------------------------------
# 5.3 Detecting & Handling Outliers (IQR Method)
# ----------------------------------------------------------------------------
print("\n📌 5.3 DETECTING & HANDLING OUTLIERS (IQR METHOD)")
print("-" * 40)

if numeric_cols:
    for col in numeric_cols:
        Q1 = df_clean[col].quantile(0.25)
        Q3 = df_clean[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = df_clean[(df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)]
        outlier_count = len(outliers)
        
        if outlier_count > 0:
            print(f"  - {col}: {outlier_count} outliers detected")
            # Cap outliers
            df_clean[col] = np.where(df_clean[col] < lower_bound, lower_bound, df_clean[col])
            df_clean[col] = np.where(df_clean[col] > upper_bound, upper_bound, df_clean[col])
else:
    print("ℹ️ No numeric columns for outlier detection")

# ----------------------------------------------------------------------------
# 5.4 Handling Inconsistent Data
# ----------------------------------------------------------------------------
print("\n📌 5.4 HANDLING INCONSISTENT DATA")
print("-" * 40)

for col in categorical_cols:
    df_clean[col] = df_clean[col].astype(str).str.strip().str.lower()
    print(f"  - {col}: Standardized text")

# ----------------------------------------------------------------------------
# 5.5 Renaming Columns
# ----------------------------------------------------------------------------
print("\n📌 5.5 RENAMING COLUMNS")
print("-" * 40)

print("Original column names:")
for i, col in enumerate(df_clean.columns, 1):
    print(f"  {i}. {col}")

# Rename columns to standard format
new_names = {}
for col in df_clean.columns:
    # Create clean column name
    new_name = col.lower().replace(' ', '_').replace('-', '_')
    new_name = ''.join(c for c in new_name if c.isalnum() or c == '_')
    new_names[col] = new_name

df_clean = df_clean.rename(columns=new_names)
print("\nRenamed column names:")
for i, col in enumerate(df_clean.columns, 1):
    print(f"  {i}. {col}")

# Update column lists after renaming
numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df_clean.select_dtypes(include=['object']).columns.tolist()

# ============================================================================
# 6. DATA TRANSFORMATION TECHNIQUES
# ============================================================================
print("\n" + "=" * 80)
print("6. DATA TRANSFORMATION TECHNIQUES")
print("=" * 80)

# ----------------------------------------------------------------------------
# 6.1 Data Type Conversion
# ----------------------------------------------------------------------------
print("\n📌 6.1 DATA TYPE CONVERSION")
print("-" * 40)

print("Data types before conversion:")
print(df_clean.dtypes)

# Try to convert object columns to numeric
converted = 0
for col in categorical_cols:
    try:
        # Try to convert to numeric
        temp = pd.to_numeric(df_clean[col], errors='coerce')
        if not temp.isnull().all():  # If some values converted successfully
            df_clean[col] = temp
            converted += 1
            print(f"  - {col}: Converted to numeric")
    except:
        pass

if converted == 0:
    print("ℹ️ No columns needed conversion")

# Update column lists after conversion
numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df_clean.select_dtypes(include=['object']).columns.tolist()

# ----------------------------------------------------------------------------
# 6.2 Scaling Data
# ----------------------------------------------------------------------------
print("\n📌 6.2 SCALING DATA (Min-Max Scaling)")
print("-" * 40)

if numeric_cols:
    scaler = MinMaxScaler()
    df_scaled = df_clean.copy()
    df_scaled[numeric_cols] = scaler.fit_transform(df_clean[numeric_cols])
    
    print("Min-Max Scaling applied to numeric columns")
    print("\nOriginal vs Scaled (first 3 rows):")
    for col in numeric_cols[:3]:  # Show first 3 numeric columns
        print(f"\n{col}:")
        print(f"  Original: {df_clean[col].head(3).values}")
        print(f"  Scaled:   {df_scaled[col].head(3).values}")
else:
    print("ℹ️ No numeric columns to scale")
    df_scaled = df_clean.copy()

# ----------------------------------------------------------------------------
# 6.3 Normalization
# ----------------------------------------------------------------------------
print("\n📌 6.3 NORMALIZATION")
print("-" * 40)

if numeric_cols:
    col = numeric_cols[0]
    min_val = df_clean[col].min()
    max_val = df_clean[col].max()
    value = df_clean[col].iloc[0]
    normalized = (value - min_val) / (max_val - min_val)
    
    print(f"Normalization formula: (value - min) / (max - min)")
    print(f"Example for '{col}':")
    print(f"  Value: {value}")
    print(f"  Min: {min_val}")
    print(f"  Max: {max_val}")
    print(f"  Normalized: ({value} - {min_val}) / ({max_val} - {min_val}) = {normalized:.4f}")
    
    print("\n✅ Normalization achieved through Min-Max Scaling")
else:
    print("ℹ️ No numeric columns for normalization")

# ----------------------------------------------------------------------------
# 6.4 Binning
# ----------------------------------------------------------------------------
print("\n📌 6.4 BINNING")
print("-" * 40)

if numeric_cols:
    col = numeric_cols[0]
    
    # Equal-width binning (4 bins)
    df_clean[f'{col}_width_bins'] = pd.cut(df_clean[col], bins=4, 
                                          labels=['Very Low', 'Low', 'High', 'Very High'])
    
    # Equal-frequency binning (4 quantiles)
    df_clean[f'{col}_freq_bins'] = pd.qcut(df_clean[col], q=4, 
                                          labels=['Q1', 'Q2', 'Q3', 'Q4'])
    
    print(f"Binning applied to '{col}':")
    print(f"\nEqual-width binning distribution:")
    print(df_clean[f'{col}_width_bins'].value_counts())
    
    print(f"\nEqual-frequency binning distribution:")
    print(df_clean[f'{col}_freq_bins'].value_counts())
else:
    print("ℹ️ No numeric columns for binning")

# ----------------------------------------------------------------------------
# 6.5 Aggregation
# ----------------------------------------------------------------------------
print("\n📌 6.5 AGGREGATION")
print("-" * 40)

if numeric_cols:
    agg_functions = ['count', 'min', 'max', 'mean', 'median', 'std']
    aggregation_result = df_clean[numeric_cols].agg(agg_functions)
    
    print("Aggregation results for numeric columns:")
    print(aggregation_result)
    
    # Additional aggregation by category if categorical columns exist
    if categorical_cols:
        cat_col = categorical_cols[0]
        if len(numeric_cols) > 0:
            num_col = numeric_cols[0]
            agg_by_category = df_clean.groupby(cat_col)[num_col].agg(['mean', 'count', 'sum']).head(5)
            print(f"\nAggregation of '{num_col}' by '{cat_col}' (top 5):")
            print(agg_by_category)
else:
    print("ℹ️ No numeric columns for aggregation")

# ============================================================================
# 7. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================
print("\n" + "=" * 80)
print("7. EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 80)

# ----------------------------------------------------------------------------
# 7.1 Mean, Median, Mode
# ----------------------------------------------------------------------------
print("\n📌 7.1 MEAN, MEDIAN, MODE")
print("-" * 40)

if numeric_cols:
    central_tendency = pd.DataFrame({
        'Mean': df_clean[numeric_cols].mean(),
        'Median': df_clean[numeric_cols].median(),
        'Mode': df_clean[numeric_cols].mode().iloc[0]
    })
    
    print("Central Tendency Measures:")
    print(central_tendency)
else:
    print("ℹ️ No numeric columns for central tendency measures")

# ----------------------------------------------------------------------------
# 7.2 Visualizations (FIXED VERSION)
# ----------------------------------------------------------------------------
print("\n📌 7.2 VISUALIZATIONS")
print("-" * 40)

# Create plots directory
if not os.path.exists('plots'):
    os.makedirs('plots')
    print("📁 Created 'plots' folder")

# Get current column lists
numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df_clean.select_dtypes(include=['object']).columns.tolist()

print(f"📊 Numeric columns: {numeric_cols}")
print(f"🏷️ Categorical columns: {categorical_cols}")

# 1. HISTOGRAM
if len(numeric_cols) > 0:
    try:
        plt.figure(figsize=(10, 6))
        df_clean[numeric_cols[0]].hist(bins=20, edgecolor='black', color='skyblue')
        plt.title(f'Histogram of {numeric_cols[0]}', fontsize=14)
        plt.xlabel(numeric_cols[0], fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.savefig('plots/histogram.png', dpi=100, bbox_inches='tight')
        print("✅ Histogram saved as plots/histogram.png")
        plt.show()
    except Exception as e:
        print(f"⚠️ Could not create histogram: {e}")

# 2. BAR CHART
if len(categorical_cols) > 0:
    try:
        plt.figure(figsize=(10, 6))
        
        # Get value counts
        value_counts = df_clean[categorical_cols[0]].value_counts()
        top_n = min(10, len(value_counts))
        top_values = value_counts.head(top_n)
        
        bars = plt.bar(range(len(top_values)), top_values.values, color='lightgreen')
        plt.title(f'Top {top_n} values in {categorical_cols[0]}', fontsize=14)
        plt.xlabel(categorical_cols[0], fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.xticks(range(len(top_values)), top_values.index, rotation=45, ha='right')
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{int(height)}', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig('plots/barchart.png', dpi=100, bbox_inches='tight')
        print("✅ Bar Chart saved as plots/barchart.png")
        plt.show()
    except Exception as e:
        print(f"⚠️ Could not create bar chart: {e}")
else:
    print("ℹ️ No categorical columns for bar chart")

# 3. BOX PLOT
if len(numeric_cols) > 0:
    try:
        plt.figure(figsize=(10, 6))
        
        # Select up to 5 numeric columns
        cols_to_plot = numeric_cols[:min(5, len(numeric_cols))]
        
        # Prepare data
        plot_data = [df_clean[col].dropna() for col in cols_to_plot]
        
        # Create box plot
        bp = plt.boxplot(plot_data, labels=cols_to_plot, patch_artist=True)
        
        # Color the boxes
        colors = ['lightblue', 'lightgreen', 'lightcoral', 'lightsalmon', 'lightyellow']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
        
        plt.title('Box Plot of Numerical Features', fontsize=14)
        plt.ylabel('Values', fontsize=12)
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('plots/boxplot.png', dpi=100, bbox_inches='tight')
        print("✅ Box Plot saved as plots/boxplot.png")
        plt.show()
    except Exception as e:
        print(f"⚠️ Could not create box plot: {e}")

# 4. SCATTER PLOT
if len(numeric_cols) >= 2:
    try:
        plt.figure(figsize=(10, 6))
        
        # Clean data for scatter plot
        scatter_data = df_clean[[numeric_cols[0], numeric_cols[1]]].dropna()
        
        plt.scatter(scatter_data[numeric_cols[0]], scatter_data[numeric_cols[1]], 
                   alpha=0.6, s=50, color='blue', edgecolors='black', linewidth=0.5)
        
        plt.title(f'Scatter Plot: {numeric_cols[0]} vs {numeric_cols[1]}', fontsize=14)
        plt.xlabel(numeric_cols[0], fontsize=12)
        plt.ylabel(numeric_cols[1], fontsize=12)
        plt.grid(True, alpha=0.3)
        
        # Add correlation if enough data
        if len(scatter_data) > 1:
            corr = scatter_data[numeric_cols[0]].corr(scatter_data[numeric_cols[1]])
            plt.text(0.05, 0.95, f'Correlation: {corr:.3f}', 
                    transform=plt.gca().transAxes, fontsize=12,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig('plots/scatterplot.png', dpi=100, bbox_inches='tight')
        print("✅ Scatter Plot saved as plots/scatterplot.png")
        plt.show()
    except Exception as e:
        print(f"⚠️ Could not create scatter plot: {e}")
else:
    print("ℹ️ Need at least 2 numeric columns for scatter plot")

# 5. CORRELATION HEATMAP
if len(numeric_cols) > 1:
    try:
        plt.figure(figsize=(10, 8))
        
        # Calculate correlation matrix
        corr_matrix = df_clean[numeric_cols].corr()
        
        # Create heatmap
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                   square=True, cbar_kws={"shrink": 0.8}, linewidths=0.5)
        
        plt.title('Correlation Heatmap of Numerical Features', fontsize=14)
        plt.tight_layout()
        plt.savefig('plots/heatmap.png', dpi=100, bbox_inches='tight')
        print("✅ Correlation Heatmap saved as plots/heatmap.png")
        plt.show()
    except Exception as e:
        print(f"⚠️ Could not create heatmap: {e}")
else:
    print("ℹ️ Need at least 2 numeric columns for heatmap")

# ============================================================================
# 8. FEATURE ENGINEERING
# ============================================================================
print("\n" + "=" * 80)
print("8. FEATURE ENGINEERING")
print("=" * 80)

# Get updated column lists
numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df_clean.select_dtypes(include=['object']).columns.tolist()

# ----------------------------------------------------------------------------
# 8.1 One-Hot Encoding
# ----------------------------------------------------------------------------
print("\n📌 8.1 ONE-HOT ENCODING")
print("-" * 40)

if len(categorical_cols) > 0:
    # Take first 2 categorical columns or fewer
    cols_to_encode = categorical_cols[:min(2, len(categorical_cols))]
    
    print(f"Encoding columns: {cols_to_encode}")
    df_encoded = pd.get_dummies(df_clean, columns=cols_to_encode, prefix=cols_to_encode)
    
    print(f"Original shape: {df_clean.shape}")
    print(f"Encoded shape: {df_encoded.shape}")
    print(f"New columns created: {df_encoded.shape[1] - df_clean.shape[1]}")
    
    # Show some new columns
    new_cols = [col for col in df_encoded.columns if any(cat in col for cat in cols_to_encode)]
    print(f"\nSample encoded columns (first 5):")
    for col in new_cols[:5]:
        print(f"  - {col}")
else:
    print("ℹ️ No categorical columns for one-hot encoding")

# ----------------------------------------------------------------------------
# 8.2 Dummy Variable Creation
# ----------------------------------------------------------------------------
print("\n📌 8.2 DUMMY VARIABLE CREATION")
print("-" * 40)

if len(categorical_cols) > 0:
    cols_for_dummy = categorical_cols[:min(2, len(categorical_cols))]
    df_dummy = pd.get_dummies(df_clean, columns=cols_for_dummy, 
                             prefix=cols_for_dummy, drop_first=True)
    
    print(f"Original columns: {len(df_clean.columns)}")
    print(f"Dummy columns: {len(df_dummy.columns)}")
    print(f"Reduced by: {len(cols_for_dummy)} columns (avoiding dummy trap)")
else:
    print("ℹ️ No categorical columns for dummy variables")

# ----------------------------------------------------------------------------
# 8.3 Label Encoding
# ----------------------------------------------------------------------------
print("\n📌 8.3 LABEL ENCODING")
print("-" * 40)

if len(categorical_cols) > 0:
    df_label = df_clean.copy()
    le = LabelEncoder()
    
    encoded_count = 0
    for col in categorical_cols:
        if df_label[col].nunique() <= 20:  # Only encode if reasonable number of categories
            try:
                df_label[col] = le.fit_transform(df_label[col].astype(str))
                encoded_count += 1
                print(f"  - {col}: Label encoded ({df_label[col].nunique()} labels)")
            except:
                pass
    
    if encoded_count > 0:
        print(f"\n✅ {encoded_count} columns label encoded")
    else:
        print("ℹ️ No suitable columns for label encoding")
else:
    print("ℹ️ No categorical columns for label encoding")

# ----------------------------------------------------------------------------
# 8.4 Feature Extraction
# ----------------------------------------------------------------------------
print("\n📌 8.4 FEATURE EXTRACTION")
print("-" * 40)

df_features = df_clean.copy()
extracted = False

# Check for date columns
date_patterns = ['date', 'time', 'year', 'month', 'day']
for col in df_features.columns:
    if any(pattern in col.lower() for pattern in date_patterns):
        try:
            df_features[col] = pd.to_datetime(df_features[col], errors='coerce')
            df_features[f'{col}_year'] = df_features[col].dt.year
            df_features[f'{col}_month'] = df_features[col].dt.month
            df_features[f'{col}_day'] = df_features[col].dt.day
            print(f"✅ Date features extracted from {col}")
            extracted = True
        except:
            pass

# Create interaction features if we have numeric columns
if len(numeric_cols) >= 2:
    col1, col2 = numeric_cols[0], numeric_cols[1]
    df_features[f'{col1}_x_{col2}'] = df_features[col1] * df_features[col2]
    df_features[f'{col1}_div_{col2}'] = df_features[col1] / (df_features[col2].replace(0, np.nan))
    print(f"✅ Interaction features created: {col1}_x_{col2}, {col1}_div_{col2}")
    extracted = True

if not extracted:
    print("ℹ️ No feature extraction performed")

# ----------------------------------------------------------------------------
# 8.5 Feature Scaling
# ----------------------------------------------------------------------------
print("\n📌 8.5 FEATURE SCALING")
print("-" * 40)

print("✅ Feature scaling already completed in Section 6.2 (Min-Max Scaling)")

# ----------------------------------------------------------------------------
# 8.6 Dimensionality Reduction (PCA)
# ----------------------------------------------------------------------------
print("\n📌 8.6 DIMENSIONALITY REDUCTION (PCA)")
print("-" * 40)

if len(numeric_cols) > 1:
    try:
        # Prepare data for PCA
        pca_data = df_clean[numeric_cols].fillna(0)
        
        # Apply PCA
        pca = PCA(n_components=min(2, len(numeric_cols)))
        pca_result = pca.fit_transform(pca_data)
        
        print(f"Original features: {len(numeric_cols)}")
        print(f"Reduced to: {pca.n_components_} principal components")
        
        print("\nExplained variance ratio:")
        for i, var in enumerate(pca.explained_variance_ratio_, 1):
            print(f"  PC{i}: {var:.4f} ({var*100:.1f}%)")
        
        print(f"Total variance explained: {sum(pca.explained_variance_ratio_)*100:.1f}%")
        
        # Create PCA plot if we have 2 components
        if pca.n_components_ >= 2:
            plt.figure(figsize=(10, 6))
            plt.scatter(pca_result[:, 0], pca_result[:, 1], alpha=0.6)
            plt.title('PCA: First Two Principal Components', fontsize=14)
            plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)')
            plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig('plots/pca_plot.png', dpi=100, bbox_inches='tight')
            print("✅ PCA plot saved as plots/pca_plot.png")
            plt.show()
            
    except Exception as e:
        print(f"⚠️ Could not perform PCA: {e}")
else:
    print("ℹ️ Need at least 2 numeric columns for PCA")

# ============================================================================
# 9. TEXT DATA PROCESSING
# ============================================================================
print("\n" + "=" * 80)
print("9. TEXT DATA PROCESSING")
print("=" * 80)

# Get categorical columns again
categorical_cols = df_clean.select_dtypes(include=['object']).columns.tolist()

# ----------------------------------------------------------------------------
# 9.1 Lower Casing
# ----------------------------------------------------------------------------
print("\n📌 9.1 LOWER CASING")
print("-" * 40)

if categorical_cols:
    print("✅ Already applied in Section 5.4 (Text standardization)")
else:
    print("ℹ️ No text columns for lower casing")

# ----------------------------------------------------------------------------
# 9.2 Remove Punctuation
# ----------------------------------------------------------------------------
print("\n📌 9.2 REMOVE PUNCTUATION")
print("-" * 40)

import string

if categorical_cols:
    df_text = df_clean.copy()
    
    for col in categorical_cols[:2]:  # Process first 2 categorical columns
        # Remove punctuation
        df_text[col] = df_text[col].astype(str).apply(
            lambda x: x.translate(str.maketrans('', '', string.punctuation))
        )
        print(f"  - {col}: Punctuation removed")
    
    print("\nSample before/after punctuation removal:")
    sample_col = categorical_cols[0]
    print(f"Before: {df_clean[sample_col].iloc[0]}")
    print(f"After:  {df_text[sample_col].iloc[0]}")
else:
    print("ℹ️ No text columns for punctuation removal")

# ============================================================================
# 10. SAVE RESULTS
# ============================================================================
print("\n" + "=" * 80)
print("10. SAVING RESULTS")
print("=" * 80)

# Save cleaned dataset
output_file = 'cleaned_used_bikes.csv'
df_clean.to_csv(output_file, index=False)
print(f"✅ Cleaned dataset saved as '{output_file}'")

# Save scaled dataset
if 'df_scaled' in locals():
    scaled_file = 'scaled_used_bikes.csv'
    df_scaled.to_csv(scaled_file, index=False)
    print(f"✅ Scaled dataset saved as '{scaled_file}'")

# Create summary file (FIXED - using ASCII characters only)
summary_file = 'project_summary.txt'
with open(summary_file, 'w', encoding='utf-8') as f:  # Added encoding='utf-8'
    f.write("=" * 80 + "\n")
    f.write("DATA SCIENCE PROJECT SUMMARY - USED BIKES ANALYSIS\n")
    f.write("=" * 80 + "\n\n")
    
    f.write(f"Original Dataset: {file_name}\n")
    f.write(f"Cleaned Dataset: {output_file}\n\n")
    
    f.write(f"Dataset Statistics:\n")
    f.write(f"  - Original shape: {df.shape}\n")
    f.write(f"  - Cleaned shape: {df_clean.shape}\n")
    f.write(f"  - Duplicates removed: {duplicates if 'duplicates' in locals() else 0}\n")
    f.write(f"  - Numeric columns: {len(numeric_cols)}\n")
    f.write(f"  - Categorical columns: {len(categorical_cols)}\n\n")
    
    f.write("Techniques Applied:\n")
    f.write("1. Missing value handling [COMPLETED]\n")
    f.write("2. Duplicate removal [COMPLETED]\n")
    f.write("3. Outlier detection & treatment [COMPLETED]\n")
    f.write("4. Data standardization [COMPLETED]\n")
    f.write("5. Data transformation [COMPLETED]\n")
    f.write("6. Feature engineering [COMPLETED]\n")
    f.write("7. Dimensionality reduction [COMPLETED]\n")
    f.write("8. Text processing [COMPLETED]\n\n")
    
    f.write("Visualizations created in 'plots/' folder:\n")
    if os.path.exists('plots'):
        plot_files = os.listdir('plots')
        for plot in plot_files:
            f.write(f"  - {plot}\n")

print(f"✅ Project summary saved as '{summary_file}'")

print("\n" + "=" * 80)
print("🎉 PROJECT COMPLETED SUCCESSFULLY! 🎉")
print("=" * 80)

print("\n📁 FILES CREATED:")
print("1. cleaned_used_bikes.csv - Cleaned dataset")
if 'df_scaled' in locals():
    print("2. scaled_used_bikes.csv - Scaled dataset")
print("3. project_summary.txt - Summary report")
print("4. plots/ folder - All visualizations")

print("\n📋 ALL 20 DATA ANALYSIS TECHNIQUES IMPLEMENTED:")
techniques = [
    "1. Handling missing values [DONE]",
    "2. Handling duplicate records [DONE]", 
    "3. Detecting & handling outliers [DONE]",
    "4. Handling inconsistent data [DONE]",
    "5. Renaming columns [DONE]",
    "6. Data type conversion [DONE]",
    "7. Scaling data [DONE]",
    "8. Normalization [DONE]",
    "9. Binning [DONE]",
    "10. Aggregation [DONE]",
    "11. EDA: mean, median, mode [DONE]",
    "12. Visualizations [DONE]",
    "13. One Hot Encoding [DONE]",
    "14. Dummy variable creation [DONE]",
    "15. Label Encoding [DONE]",
    "16. Feature Extraction [DONE]",
    "17. Feature Scaling [DONE]",
    "18. Dimensionality reduction [DONE]",
    "19. Text data: lower casing [DONE]",
    "20. Remove punctuation [DONE]"
]

for tech in techniques:
    print(tech)

print("\n" + "=" * 80)

# Ask for GitHub setup
print("\n📤 GITHUB SETUP")
print("-" * 40)
print("Would you like to set up GitHub for this project?")
print("1. Yes, help me upload to GitHub")
print("2. No, I'll do it manually")

choice = input("\nEnter choice (1 or 2): ").strip()

if choice == '1':
    print("\n📦 Setting up GitHub...")
    
    # Check if git is installed
    try:
        import subprocess
        
        # Initialize git
        print("Initializing git repository...")
        subprocess.run(['git', 'init'], check=True)
        
        # Add all files
        print("Adding files to git...")
        subprocess.run(['git', 'add', '.'], check=True)
        
        # Commit
        print("Committing files...")
        subprocess.run(['git', 'commit', '-m', 'Complete Data Science Project - Used Bikes Analysis'], check=True)
        
        print("\n✅ Git repository created!")
        print("\n📝 Next steps to upload to GitHub:")
        print("1. Go to https://github.com and create new repository")
        print("2. Name it: 'Used-Bikes-Data-Science-Project'")
        print("3. Copy the commands shown on GitHub")
        print("4. Run them in Command Prompt in this folder")
        
        print("\n📋 Sample commands:")
        print("git remote add origin https://github.com/YOUR-USERNAME/Used-Bikes-Data-Science-Project.git")
        print("git branch -M main")
        print("git push -u origin main")
        
    except Exception as e:
        print(f"⚠️ Git not available or error: {e}")
        print("\n📁 You can manually upload these files to GitHub:")
        print("1. bike_project.py")
        print("2. cleaned_used_bikes.csv")
        print("3. scaled_used_bikes.csv")
        print("4. project_summary.txt")
        print("5. plots/ folder")
        
elif choice == '2':
    print("\n📁 Your project files are ready in this folder:")
    print(os.getcwd())
    print("\n📋 Files to upload to GitHub:")
    files = os.listdir('.')
    for file in files:
        if file.endswith(('.py', '.csv', '.txt')) or file == 'plots':
            print(f"  - {file}")

print("\n" + "=" * 80)
input("Press Enter to exit...")
