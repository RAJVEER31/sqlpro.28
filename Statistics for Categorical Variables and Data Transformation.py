#1. Check if any null values are present in the dataset
#2. Handle missing values if any
#3. Find the frequency of categories for feature Genre
#4. Find the median value of feature Genre
#5. Create a bar chart and pie chart for feature Genre
#6. Create a new data frame that consists of only numerical features and check the spread of its features using a boxplot
#7. Transform data using Normalization or Standardization according to the observation in the previous step

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
data = pd.read_csv('Bestsellers with categories.csv')
#1. Check if any null values are present in the dataset
print(data.isnull().sum())
#2. Handle missing values if any
# For this dataset, we will drop rows with missing values
data.dropna(inplace=True)
#3. Find the frequency of categories for feature Genre
genre_frequency = data['Genre'].value_counts()
print(genre_frequency)
#4. Find the median value of feature Genre
# Since Genre is a categorical variable, we cannot find the median. Instead, we can find the mode.
genre_mode = data['Genre'].mode()[0]
print(f"The mode of the Genre feature is: {genre_mode}")
#5. Create a bar chart and pie chart for feature Genre
plt.figure(figsize=(12, 5))
# Bar chart
plt.subplot(1, 2, 1)
sns.countplot(x='Genre', data=data)
plt.title('Bar Chart of Genre')
# Pie chart
plt.subplot(1, 2, 2)
plt.pie(genre_frequency, labels=genre_frequency.index, autopct='%1.1f%%', startangle=140)
plt.title('Pie Chart of Genre')
plt.tight_layout()
plt.show()
#6. Create a new data frame that consists of only numerical features and check the spread of its features using a boxplot
numerical_data = data.select_dtypes(include=['float64', 'int64'])
plt.figure(figsize=(10, 6))
sns.boxplot(data=numerical_data)
plt.title('Boxplot of Numerical Features')
plt.xticks(rotation=45)
plt.show()
#7. Transform data using Normalization or Standardization according to the observation in the previous step
from sklearn.preprocessing import StandardScaler, MinMaxScaler
# Based on the boxplot, we can decide whether to use normalization or standardization. If the data is normally distributed, we can use standardization; otherwise, we can use normalization.
# For this example, let's assume we will use Standardization
scaler = StandardScaler()
scaled_data = scaler.fit_transform(numerical_data)
scaled_df = pd.DataFrame(scaled_data, columns=numerical_data.columns)
# Display the first few rows of the scaled data
print(scaled_df.head())