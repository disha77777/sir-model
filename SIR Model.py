import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

beta = 0.3   # Infection rate
gamma = 0.1  # Recovery rate
N = 1000     # Total population
I0 = 1       # Initial infected
R0 = 0       # Initial recovered
S0 = N - I0 - R0  # Initial susceptible
t_max = 160  # Number of days to simulate

def sir_model(y, t, beta, gamma):
    S, I, R = y
    dSdt = -beta * S * I / N
    dIdt = beta * S * I / N - gamma * I
    dRdt = gamma * I
    return [dSdt, dIdt, dRdt]

initial_conditions = [S0, I0, R0]
t = np.linspace(0, t_max, t_max)  # time grid

solution = odeint(sir_model, initial_conditions, t, args=(beta, gamma))
S, I, R = solution.T

plt.figure(figsize=(10, 6))
plt.plot(t, S, label='Susceptible', color='blue')
plt.plot(t, I, label='Infected', color='red')
plt.plot(t, R, label='Recovered', color='green')
plt.title('SIR Model: Disease Spread Over Time')
plt.xlabel('Time (days)')
plt.ylabel('Population')
plt.legend()
plt.grid(True)
plt.show()

infected_data = I.reshape(-1, 1)

from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler(feature_range=(0, 1))
infected_scaled = scaler.fit_transform(infected_data)

def create_dataset(data, look_back=5):
    X, y = [], []
    for i in range(len(data) - look_back):
        X.append(data[i:(i+look_back), 0])
        y.append(data[i + look_back, 0])
    return np.array(X), np.array(y)

look_back = 10
X, y = create_dataset(infected_scaled, look_back)

X = np.reshape(X, (X.shape[0], X.shape[1], 1))

split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

model = Sequential()
model.add(LSTM(50, activation='relu', input_shape=(look_back, 1)))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mse')

history = model.fit(X_train, y_train, epochs=50, batch_size=8, validation_data=(X_test, y_test), verbose=1)

predictions = model.predict(X_test)
predictions = scaler.inverse_transform(predictions.reshape(-1, 1))
y_test_rescaled = scaler.inverse_transform(y_test.reshape(-1, 1))

plt.figure(figsize=(10, 6))
plt.plot(range(len(y_test_rescaled)), y_test_rescaled, label='True Infected')
plt.plot(range(len(predictions)), predictions, label='Predicted Infected', linestyle='--')
plt.title('LSTM Forecast of Infected Population')
plt.xlabel('Time steps')
plt.ylabel('Infected Population')
plt.legend()
plt.grid(True)
plt.show()
```
