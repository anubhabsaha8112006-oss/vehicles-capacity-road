import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as snc
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.metrics import r2_score,mean_absolute_error,root_mean_squared_error
info = pd.read_csv(r"C:\Users\ANEBHAB\Downloads\road_network.csv")
info = info.drop(["road_id", "road_name", "last_maintenance_date", "district"], axis = 1)
info["road_type"] = info["road_type"].map({"Jalan Tol":0 , "Jalan Lingkungan" :1, "Jalan Kolektor":2, "Jalan Lokal":3, "Jalan Arteri":4})
info["surface_condition"] = info["surface_condition"].map({"Baik":0, "Cukup":1, "Rusak Ringan":2, "Rusak Berat":3})
y = info["capacity_vehicles_per_hour"]
x = info[["road_type", "lanes", "speed_limit_kmh", "has_bus_lane", "toll_rate_rp","avg_daily_traffic"]]
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)
model = RandomForestRegressor(n_estimators=100 , random_state=42)
model.fit(x_train , y_train)
pred_train = model.predict(x_train)
pred_test = model.predict(x_test)

print("train data score = ", r2_score(pred_train , y_train))
print("test data r2 score = ", r2_score(pred_test , y_test))
print("test data mae score = ", mean_absolute_error(pred_test , y_test))
print("test data rmse score = ", root_mean_squared_error(pred_test , y_test))
resi = pred_test - y_test
residual_test = pd.DataFrame({
    "x" : np.array(resi).ravel(),
    "y" : np.array(pred_test).ravel()
})
snc.histplot(data = residual_test , x = "x", kde = True)
plt.title("Test Data random forset")
plt.show()
resi_new = pred_train - y_train
residual_train = pd.DataFrame({
    "x" : np.array(resi_new).ravel()
})
snc.histplot(data = residual_train , x = "x", kde = True)
plt.title("Train Data random forest")
plt.show()
snc.scatterplot(data = residual_test, x="y", y = "x")
plt.axhline(y = 0)
plt.title("ressidual random forest")
plt.show()
import joblib
joblib.dump(model , "model.pkl")