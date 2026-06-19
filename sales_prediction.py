import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
df = pd.read_csv("advertising.csv",sep="\t")
print("\n===== FIRST 5 ROWS =====")
print(df.head())
print("\n===== DATASET INFO =====")
print(df.info())
print("\n===== MISSING VALUES =====")
print(df.isnull().sum())
sns.pairplot(df)
plt.savefig("sales_pairplot.png")
plt.close()
X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
print("\n===== MODEL PERFORMANCE =====")
print("R2 Score:", round(r2, 4))
print("MAE:", round(mae, 4))
sample = [[230.1, 37.8, 69.2]]
prediction = model.predict(sample)
print("\n===== SAMPLE PREDICTION =====")
print("Predicted Sales:", round(prediction[0], 2))
print("\nProject Executed Successfully")