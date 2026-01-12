# Global Terrorism Database (GTD) Analysis Project

## Project Overview
This is a data visualization project analyzing the Global Terrorism Database (GTD) using Python in Jupyter notebooks. The primary workflow involves data cleaning, feature engineering, imputation, and visualization of terrorism incidents from 1970-2017.

## Data Architecture

### Raw Dataset
- **Source**: `globalterrorismdb_0718dist.csv` (181,691 records × 135 columns)
- **Encoding**: Uses `latin1` encoding (not UTF-8) when reading CSV files
- **Cleaned Output**: `gtd_clean_4.csv` (32 columns after cleaning pipeline)

### Column Naming Pattern
The dataset originally uses coded columns with `_txt` variants:
- Numeric ID columns (e.g., `country`, `region`, `attacktype1`) contain codes
- Text columns (e.g., `country_txt`, `region_txt`) contain human-readable values
- **Convention**: Always keep `_txt` columns and drop numeric ID versions
- Post-cleaning: Renamed to meaningful names without `_txt` suffix (see column mapping below)

### Key Column Categories After Cleaning
1. **Temporal**: `year`, `month`, `day` (original: `iyear`, `imonth`, `iday`)
2. **Binary Flags** (0/1): All columns ending in `_flag` (16 total)
   - `attack_success_flag`, `suicide_attack_flag`, `international_attack_flag`, etc.
3. **Location**: `country`, `region`, `province_state`, `city`, `latitude`, `longitude`, `location_specificity`
4. **Attack Details**: `attack_type`, `target_type`, `target_nationality`, `perpetrator_group`
5. **Weapons**: `weapon_type`, `weapon_subtype`
6. **Casualties**: `num_killed`, `num_killed_us`, `num_wounded`, `num_wounded_us`

## Data Cleaning Workflow

### Phase 1: Column Reduction (135 → 32 columns)
1. Drop columns with ≥50% missing values
2. Remove numeric ID columns (keep only `_txt` variants)
3. Drop combined summary flags (`INT_LOG`, `INT_IDEO`, `INT_MISC`) - keep `INT_ANY`
4. Remove GTD metadata columns (`crit1`, `crit2`, `crit3`, `eventid`, `dbsource`, `scite1`)
5. Drop terrorist count columns (`nperps`, `nperpcap`, `nkillter`, `nwoundte`) due to 84%+ missing data
6. Remove free-text descriptive fields (`summary`, `corp1`, `target1`, `weapdetail`, etc.)

### Phase 2: Column Renaming
Apply comprehensive rename mapping to create semantic column names (see cell #VSC-3665d453 for full mapping).

### Phase 3: Missing Value Handling
1. **Replace placeholder values**: `-99`, `-9`, `-1`, empty strings → `np.nan`
2. **Imputation for binary flags** (<20% missing):
   - Use **Logistic Regression** models for prediction-based imputation
   - Predictors: Zero-missing columns (temporal, location, other complete flags)
   - Target columns: `multiple_attacks_flag`, `terrorism_doubt_flag`, `hostage_kidnapping_flag`, `group_uncertain_flag`
   - Pipeline: `ColumnTransformer` with `OneHotEncoder` for categorical + passthrough for numeric

### Imputation Pattern
```python
# Standard preprocessing pipeline for flag imputation
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

preprocessor = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols),
    ('num', 'passthrough', numeric_cols)
])

model = Pipeline([
    ('prep', preprocessor),
    ('clf', LogisticRegression(max_iter=1000))
])
```

## Development Conventions

### Notebook Structure
- **Markdown cells**: Used for section headers and explanatory notes (not executable)
- **Code cells**: Sequential execution expected; run cells in order from top to bottom
- **Output format**: Print statements show shape, counts, and percentages for validation

### Data Exploration Pattern
```python
# Standard missing value analysis (used multiple times)
column_dict = {}
for index, column in enumerate(df.columns, start=1):
    missing_count = df[column].isnull().sum()
    missing_percent = (missing_count / len(df)) * 100
    column_dict[column] = {
        "index": index,
        "column_name": column,
        "missing_count": missing_count,
        "missing_percent": missing_percent,
    }

# Sort and display
sorted_columns = sorted(column_dict.items(), 
                        key=lambda item: item[1]["missing_count"], 
                        reverse=True)
```

### Dropping Columns
- Always use `errors="ignore"` when dropping multiple columns: `df.drop(columns=cols, errors="ignore")`
- Verify shape after major operations: `print("Shape:", df.shape)`

### Export Convention
- Use `index=False` and `na_rep="NaN"` when exporting: `df.to_csv("output.csv", index=False, na_rep="NaN")`

## Key Dependencies
- `pandas`: Primary data manipulation
- `numpy`: Missing value handling (`np.nan`)
- `sklearn.linear_model.LogisticRegression`: Binary flag imputation
- `sklearn.preprocessing.OneHotEncoder`: Categorical encoding
- `sklearn.compose.ColumnTransformer`: Preprocessing pipelines
- `sklearn.pipeline.Pipeline`: Model composition

## Important Notes
- **No cell has been executed yet** - start from top and run sequentially
- The notebook contains 63 cells total (mixture of markdown and code)
- Critical threshold: 50% missing values for column dropping
- When working with categorical predictors, always use `handle_unknown='ignore'` in OneHotEncoder to handle unseen categories during prediction
