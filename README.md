# Task 1 - Data Cleaning and Preprocessing

## AI & ML Internship - Elevate Labs

## Objective

To clean and preprocess raw data and prepare it for machine learning applications using Python and data preprocessing techniques.

## Dataset

The Titanic dataset contains 891 passenger records and 12 columns, including age, gender, passenger class, ticket fare, cabin information and survival status.

Dataset Source:
https://github.com/datasciencedojo/datasets/blob/master/titanic.csv

## Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- VS Code

## Preprocessing Steps

### 1. Dataset Exploration

- Loaded the dataset using Pandas.
- Examined the first five rows.
- Identified dataset dimensions and data types.
- Checked missing values and duplicate records.
- Generated a statistical summary.

### 2. Handling Missing Values

- Age: Replaced 177 missing values using median imputation.
- Embarked: Replaced 2 missing values using mode imputation.
- Cabin: Removed the column because approximately 77% of its values were missing.

### 3. Categorical Encoding

- Applied binary encoding to the Sex column.
- Male = 0, Female = 1.
- Applied one-hot encoding to the Embarked column.

### 4. Feature Selection

Removed the following columns to simplify the dataset:

- PassengerId
- Name
- Ticket

### 5. Outlier Detection and Removal

- Visualized outliers using Seaborn boxplots.
- Applied the Interquartile Range (IQR) method to Age and Fare.
- Removed 173 records containing potential outliers.
- Generated boxplots before and after outlier removal.

### 6. Normalization

Applied MinMaxScaler to Age and Fare to transform values into a range between 0 and 1.

### 7. Standardization

Applied StandardScaler to Age and Fare to transform values to have a mean of 0 and a standard deviation of 1.

### 8. Data Export

Saved the processed datasets as separate CSV files:

- cleaned_titanic.csv
- normalized_titanic.csv
- standardized_titanic.csv

## Outlier Visualization

### Before Outlier Removal

![Before Outlier Removal](results/boxplot_before.png)

### After Outlier Removal

![After Outlier Removal](results/boxplot_after.png)

## Final Results

| Parameter | Before | After |
|---|---:|---:|
| Total Records | 891 | 718 |
| Total Columns | 12 | 10 |
| Missing Values | 866 | 0 |
| Duplicate Records in Original Data | 0 | - |
| Categorical Text Columns | 5 | 0 |

- Total records removed: 173
- Percentage of records retained: 80.58%
- Missing values remaining: 0
- Normalization: Completed
- Standardization: Completed

## Project Structure

```text
Task1-Data-Preprocessing/
|
|-- dataset/
|   |-- titanic.csv
|   |-- cleaned_titanic.csv
|   |-- normalized_titanic.csv
|   |-- standardized_titanic.csv
|
|-- results/
|   |-- boxplot_before.png
|   |-- boxplot_after.png
|
|-- preprocessing.py
|-- requirements.txt
|-- .gitignore
|-- README.md
```

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the preprocessing program:

```bash
python preprocessing.py
```

## Learning Outcomes

- Understanding dataset structure and data types.
- Handling missing values using imputation.
- Converting categorical data into numerical data.
- Detecting and removing potential outliers.
- Understanding normalization and standardization.
- Visualizing data using boxplots.
- Exporting processed datasets.

## Limitations

- IQR-based outlier removal may remove valid passenger records.
- Removing columns may result in the loss of useful information.
- For future machine learning applications, preprocessing parameters should be fitted only on training data to prevent data leakage.

## Conclusion

The Titanic dataset was successfully cleaned and preprocessed using various data preprocessing techniques. The final dataset contains 718 records and 10 numerical columns with zero missing values.

This task provided practical experience in preparing raw data for machine learning applications.

## Author

Kamil CP