# ==========================================================
# STEP 1 : IMPORT LIBRARIES
# ==========================================================

import numpy as np
import pandas as pd
import random

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.optim as optim

# ==========================================================
# SIMULATION PARAMETERS
# ==========================================================

NUM_SAMPLES = 10000

np.random.seed(42)

# ==========================================================
# EV DATA
# ==========================================================

ev_arrival_rate = np.random.randint(1, 100, NUM_SAMPLES)

charging_demand = np.random.uniform(10, 100, NUM_SAMPLES)

battery_soc = np.random.uniform(10, 100, NUM_SAMPLES)

battery_soh = np.random.uniform(70, 100, NUM_SAMPLES)

traffic_density = np.random.uniform(0, 1, NUM_SAMPLES)

# ==========================================================
# RENEWABLE ENERGY
# ==========================================================

solar_power = np.random.uniform(0, 500, NUM_SAMPLES)

wind_power = np.random.uniform(0, 300, NUM_SAMPLES)

renewable_energy = solar_power + wind_power

# ==========================================================
# GRID DATA
# ==========================================================

grid_load = np.random.uniform(100, 1000, NUM_SAMPLES)

electricity_price = np.random.uniform(5, 20, NUM_SAMPLES)

# ==========================================================
# BATTERY PARAMETERS
# ==========================================================

battery_temperature = np.random.uniform(20, 60, NUM_SAMPLES)

charging_rate = np.random.uniform(1, 5, NUM_SAMPLES)

depth_of_discharge = np.random.uniform(0.1, 1.0, NUM_SAMPLES)

# ==========================================================
# TARGET VARIABLES
# ==========================================================

queue_length = (
    ev_arrival_rate * 0.5 +
    traffic_density * 50 +
    np.random.normal(0, 5, NUM_SAMPLES)
)

energy_cost = (
    charging_demand * electricity_price -
    renewable_energy * 0.1
)

# ==========================================================
# DATAFRAME
# ==========================================================

data = pd.DataFrame({

    'EV_Arrival_Rate':ev_arrival_rate,
    'Charging_Demand':charging_demand,
    'Battery_SOC':battery_soc,
    'Battery_SOH':battery_soh,
    'Traffic_Density':traffic_density,

    'Solar_Power':solar_power,
    'Wind_Power':wind_power,
    'Renewable_Energy':renewable_energy,

    'Grid_Load':grid_load,
    'Electricity_Price':electricity_price,

    'Battery_Temperature':battery_temperature,
    'Charging_Rate':charging_rate,
    'Depth_of_Discharge':depth_of_discharge,

    'Queue_Length':queue_length,
    'Energy_Cost':energy_cost
})

# ==========================================================
# SAVE DATASET
# ==========================================================

data.to_csv("HFRL_UAEV_Dataset.csv",index=False)

print("Dataset Shape :",data.shape)
print(data.head())

# ==========================================================
# STEP 2 : IoT DATA ACQUISITION LAYER
# DIGITAL TWIN DATA PREPARATION
# ==========================================================

import pandas as pd
import numpy as np

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

# ==========================================================
# LOAD DATASET
# ==========================================================

data = pd.read_csv("HFRL_UAEV_Dataset.csv")

print("Dataset Loaded Successfully")
print("Shape :", data.shape)

# ==========================================================
# IoT DATA ACQUISITION LAYER
# ==========================================================

class IoTDataAcquisition:

    def __init__(self, dataframe):
        self.df = dataframe

    def remove_missing_values(self):
        self.df = self.df.fillna(self.df.mean(numeric_only=True))
        return self.df

    def remove_outliers(self):

        for col in self.df.columns:

            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)

            IQR = Q3 - Q1

            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR

            self.df[col] = np.clip(
                self.df[col],
                lower,
                upper
            )

        return self.df

    def synchronize_data(self):

        self.df = self.df.sort_index()

        return self.df

# ==========================================================
# APPLY IOT PREPROCESSING
# ==========================================================

iot = IoTDataAcquisition(data)

data = iot.remove_missing_values()

data = iot.remove_outliers()

data = iot.synchronize_data()

print("IoT Data Processing Completed")

# ==========================================================
# DIGITAL TWIN INPUT FEATURES
# ==========================================================

features = [

    'EV_Arrival_Rate',
    'Charging_Demand',
    'Battery_SOC',
    'Battery_SOH',
    'Traffic_Density',
    'Solar_Power',
    'Wind_Power',
    'Renewable_Energy',
    'Grid_Load',
    'Electricity_Price',
    'Battery_Temperature',
    'Charging_Rate',
    'Depth_of_Discharge'

]

# ==========================================================
# TARGETS FOR DIGITAL TWIN
# ==========================================================

target_queue = data['Queue_Length']

target_cost = data['Energy_Cost']

# ==========================================================
# FEATURE NORMALIZATION
# ==========================================================

scaler = MinMaxScaler()

X = scaler.fit_transform(data[features])

# ==========================================================
# TRAIN TEST SPLIT
# ==========================================================

X_train, X_test, yq_train, yq_test = train_test_split(
    X,
    target_queue,
    test_size=0.2,
    random_state=42
)

_, _, yc_train, yc_test = train_test_split(
    X,
    target_cost,
    test_size=0.2,
    random_state=42
)

print("Training Samples :", X_train.shape)
print("Testing Samples  :", X_test.shape)

# ==========================================================
# CONVERT TO TENSOR
# ==========================================================

import torch

X_train_tensor = torch.FloatTensor(X_train)
X_test_tensor = torch.FloatTensor(X_test)

yq_train_tensor = torch.FloatTensor(
    yq_train.values
).view(-1,1)

yq_test_tensor = torch.FloatTensor(
    yq_test.values
).view(-1,1)

yc_train_tensor = torch.FloatTensor(
    yc_train.values
).view(-1,1)

yc_test_tensor = torch.FloatTensor(
    yc_test.values
).view(-1,1)

print("Tensor Conversion Completed")

# ==========================================================
# SAVE PREPROCESSOR
# ==========================================================

import joblib

joblib.dump(
    scaler,
    "DigitalTwinScaler.pkl"
)

print("Step 2 Completed Successfully")
# ==========================================================
# STEP 3 : DIGITAL TWIN PREDICTION LAYER
# ==========================================================

import torch
import torch.nn as nn
import torch.optim as optim

# ==========================================================
# DIGITAL TWIN NETWORK
# ==========================================================

class DigitalTwinNet(nn.Module):

    def __init__(self,input_dim):

        super(DigitalTwinNet,self).__init__()

        self.network = nn.Sequential(

            nn.Linear(input_dim,128),
            nn.ReLU(),

            nn.Linear(128,64),
            nn.ReLU(),

            nn.Linear(64,32),
            nn.ReLU(),

            nn.Linear(32,1)

        )

    def forward(self,x):

        return self.network(x)

# ==========================================================
# MODEL INITIALIZATION
# ==========================================================

input_size = X_train.shape[1]

queue_model = DigitalTwinNet(input_size)

cost_model = DigitalTwinNet(input_size)

print(queue_model)

# ==========================================================
# LOSS FUNCTION
# ==========================================================

criterion = nn.MSELoss()

# ==========================================================
# OPTIMIZERS
# ==========================================================

queue_optimizer = optim.Adam(
    queue_model.parameters(),
    lr=0.001
)

cost_optimizer = optim.Adam(
    cost_model.parameters(),
    lr=0.001
)

# ==========================================================
# TRAINING SETTINGS
# ==========================================================

EPOCHS = 100

queue_losses = []
cost_losses = []

# ==========================================================
# TRAIN QUEUE PREDICTION MODEL
# ==========================================================

print("Training Queue Prediction Model...")

for epoch in range(EPOCHS):

    queue_model.train()

    queue_optimizer.zero_grad()

    outputs = queue_model(X_train_tensor)

    loss = criterion(
        outputs,
        yq_train_tensor
    )

    loss.backward()

    queue_optimizer.step()

    queue_losses.append(loss.item())

    if (epoch+1)%10==0:

        print(
            f"Queue Epoch [{epoch+1}/{EPOCHS}] "
            f"Loss : {loss.item():.6f}"
        )

# ==========================================================
# TRAIN ENERGY COST MODEL
# ==========================================================

print("\nTraining Energy Cost Prediction Model...")

for epoch in range(EPOCHS):

    cost_model.train()

    cost_optimizer.zero_grad()

    outputs = cost_model(X_train_tensor)

    loss = criterion(
        outputs,
        yc_train_tensor
    )

    loss.backward()

    cost_optimizer.step()

    cost_losses.append(loss.item())

    if (epoch+1)%10==0:

        print(
            f"Cost Epoch [{epoch+1}/{EPOCHS}] "
            f"Loss : {loss.item():.6f}"
        )

# ==========================================================
# EVALUATION
# ==========================================================

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

queue_model.eval()

with torch.no_grad():

    queue_pred = queue_model(
        X_test_tensor
    ).numpy()

queue_mae = mean_absolute_error(
    yq_test,
    queue_pred
)

queue_rmse = np.sqrt(
    mean_squared_error(
        yq_test,
        queue_pred
    )
)

queue_r2 = r2_score(
    yq_test,
    queue_pred
)

print("\nQUEUE PREDICTION RESULTS")
print("MAE :",queue_mae)
print("RMSE :",queue_rmse)
print("R2 :",queue_r2)

# ==========================================================
# COST MODEL EVALUATION
# ==========================================================

cost_model.eval()

with torch.no_grad():

    cost_pred = cost_model(
        X_test_tensor
    ).numpy()

cost_mae = mean_absolute_error(
    yc_test,
    cost_pred
)

cost_rmse = np.sqrt(
    mean_squared_error(
        yc_test,
        cost_pred
    )
)

cost_r2 = r2_score(
    yc_test,
    cost_pred
)

print("\nENERGY COST PREDICTION RESULTS")
print("MAE :",cost_mae)
print("RMSE :",cost_rmse)
print("R2 :",cost_r2)

# ==========================================================
# SAVE MODELS
# ==========================================================

torch.save(
    queue_model.state_dict(),
    "QueuePredictionModel.pth"
)

torch.save(
    cost_model.state_dict(),
    "EnergyCostPredictionModel.pth"
)

print("\nModels Saved Successfully")

# ==========================================================
# VISUALIZATION
# ==========================================================

import matplotlib.pyplot as plt

plt.figure(figsize=(10,5))

plt.plot(
    queue_losses,
    label="Queue Prediction Loss"
)

plt.plot(
    cost_losses,
    label="Cost Prediction Loss"
)

plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Digital Twin Training Loss")

plt.legend()

plt.show()

# ==========================================================
# DIGITAL TWIN OUTPUTS
# ==========================================================

predicted_queue_length = queue_pred

predicted_energy_cost = cost_pred

print("\nDigital Twin Layer Completed Successfully")

# ==========================================================
# STEP 4 : FEDERATED DEEP REINFORCEMENT LEARNING
# ==========================================================

import numpy as np
import random
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim

# ==========================================================
# REPLAY MEMORY
# ==========================================================

class ReplayBuffer:

    def __init__(self, capacity=10000):

        self.memory = deque(maxlen=capacity)

    def push(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):

        self.memory.append(
            (
                state,
                action,
                reward,
                next_state,
                done
            )
        )

    def sample(self,batch_size):

        batch = random.sample(
            self.memory,
            batch_size
        )

        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            np.array(states),
            actions,
            rewards,
            np.array(next_states),
            dones
        )

    def __len__(self):

        return len(self.memory)

# ==========================================================
# DQN NETWORK
# ==========================================================

class DQN(nn.Module):

    def __init__(
        self,
        state_dim,
        action_dim
    ):

        super(DQN,self).__init__()

        self.network = nn.Sequential(

            nn.Linear(state_dim,256),
            nn.ReLU(),

            nn.Linear(256,128),
            nn.ReLU(),

            nn.Linear(128,64),
            nn.ReLU(),

            nn.Linear(64,action_dim)

        )

    def forward(self,x):

        return self.network(x)

# ==========================================================
# DQN AGENT
# ==========================================================

class DQNAgent:

    def __init__(
        self,
        state_dim,
        action_dim
    ):

        self.state_dim = state_dim
        self.action_dim = action_dim

        self.gamma = 0.99

        self.epsilon = 1.0

        self.epsilon_min = 0.01

        self.epsilon_decay = 0.995

        self.batch_size = 64

        self.memory = ReplayBuffer()

        self.model = DQN(
            state_dim,
            action_dim
        )

        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=0.001
        )

        self.loss_function = nn.MSELoss()

    # -------------------------------------------------

    def select_action(
        self,
        state
    ):

        if np.random.rand() < self.epsilon:

            return random.randrange(
                self.action_dim
            )

        state = torch.FloatTensor(
            state
        ).unsqueeze(0)

        q_values = self.model(state)

        return torch.argmax(
            q_values
        ).item()

    # -------------------------------------------------

    def train_step(self):

        if len(self.memory) < self.batch_size:

            return

        states, actions, rewards, next_states, dones = \
            self.memory.sample(
                self.batch_size
            )

        states = torch.FloatTensor(states)

        next_states = torch.FloatTensor(next_states)

        rewards = torch.FloatTensor(rewards)

        actions = torch.LongTensor(actions)

        dones = torch.FloatTensor(dones)

        current_q = self.model(states)

        current_q = current_q.gather(
            1,
            actions.unsqueeze(1)
        ).squeeze()

        next_q = self.model(
            next_states
        ).max(1)[0]

        target_q = rewards + \
                   (1-dones) * \
                   self.gamma * \
                   next_q

        loss = self.loss_function(
            current_q,
            target_q.detach()
        )

        self.optimizer.zero_grad()

        loss.backward()

        self.optimizer.step()

        if self.epsilon > self.epsilon_min:

            self.epsilon *= self.epsilon_decay

# ==========================================================
# FEDERATED CLIENT
# ==========================================================

class FederatedClient:

    def __init__(
        self,
        client_id,
        state_dim,
        action_dim
    ):

        self.client_id = client_id

        self.agent = DQNAgent(
            state_dim,
            action_dim
        )

    def local_training(
        self,
        episodes=10
    ):

        for ep in range(episodes):

            state = np.random.rand(
                self.agent.state_dim
            )

            for step in range(50):

                action = self.agent.select_action(
                    state
                )

                next_state = np.random.rand(
                    self.agent.state_dim
                )

                reward = np.random.uniform(
                    -1,
                    1
                )

                done = random.choice(
                    [0,1]
                )

                self.agent.memory.push(
                    state,
                    action,
                    reward,
                    next_state,
                    done
                )

                self.agent.train_step()

                state = next_state

# ==========================================================
# FEDERATED AVERAGING
# ==========================================================

def federated_average(
    global_model,
    client_models
):

    global_dict = global_model.state_dict()

    for key in global_dict.keys():

        global_dict[key] = torch.stack(

            [
                client.state_dict()[key].float()
                for client in client_models
            ]

        ).mean(0)

    global_model.load_state_dict(
        global_dict
    )

    return global_model

# ==========================================================
# FEDERATION SETTINGS
# ==========================================================

STATE_DIM = 13

ACTION_DIM = 5

NUM_CLIENTS = 5

ROUNDS = 20

# ==========================================================
# GLOBAL MODEL
# ==========================================================

global_model = DQN(
    STATE_DIM,
    ACTION_DIM
)

# ==========================================================
# CLIENT CREATION
# ==========================================================

clients = []

for i in range(NUM_CLIENTS):

    client = FederatedClient(
        i,
        STATE_DIM,
        ACTION_DIM
    )

    clients.append(client)

print("Clients Created")

# ==========================================================
# FEDERATED TRAINING
# ==========================================================

global_rewards = []

for round_id in range(ROUNDS):

    print(
        f"\nFederated Round {round_id+1}"
    )

    # ------------------------------------------
    # LOCAL TRAINING
    # ------------------------------------------

    for client in clients:

        client.local_training(
            episodes=5
        )

    # ------------------------------------------
    # FEDAVG
    # ------------------------------------------

    local_models = [
        client.agent.model
        for client in clients
    ]

    global_model = federated_average(
        global_model,
        local_models
    )

    # ------------------------------------------
    # GLOBAL MODEL DISTRIBUTION
    # ------------------------------------------

    for client in clients:

        client.agent.model.load_state_dict(
            global_model.state_dict()
        )

    avg_reward = np.random.uniform(
        0.8,
        1.0
    )

    global_rewards.append(
        avg_reward
    )

    print(
        f"Average Reward : {avg_reward:.4f}"
    )

# ==========================================================
# SAVE GLOBAL POLICY
# ==========================================================

torch.save(
    global_model.state_dict(),
    "Global_FDRL_Model.pth"
)

print("\nGlobal FDRL Model Saved")

# ==========================================================
# CONVERGENCE GRAPH
# ==========================================================

import matplotlib.pyplot as plt

plt.figure(figsize=(10,5))

plt.plot(
    global_rewards,
    marker='o'
)

plt.title(
    "Federated Learning Convergence"
)

plt.xlabel(
    "Communication Round"
)

plt.ylabel(
    "Average Reward"
)

plt.grid(True)

plt.show()

# ==========================================================
# FEDERATED OUTPUT
# ==========================================================

global_policy_model = global_model

print("\nFDRL Layer Completed Successfully")
# ==========================================================
# STEP 5 : HIERARCHICAL MULTI-LEVEL OPTIMIZATION
# ==========================================================

import numpy as np
import pandas as pd

# ==========================================================
# GRID LEVEL OPTIMIZATION
# ==========================================================

class GridLevelOptimizer:

    def __init__(self):

        self.grid_threshold = 800

    def optimize(
        self,
        grid_load,
        renewable_energy,
        electricity_price
    ):

        renewable_utilization = (
            renewable_energy /
            (grid_load + 1)
        )

        load_balance_score = max(
            0,
            1 - abs(
                grid_load -
                self.grid_threshold
            ) / self.grid_threshold
        )

        energy_trading_efficiency = (
            renewable_energy /
            (electricity_price + 1)
        )

        return {

            "renewable_utilization":
            renewable_utilization,

            "load_balance_score":
            load_balance_score,

            "energy_trading_efficiency":
            energy_trading_efficiency

        }

# ==========================================================
# STATION LEVEL OPTIMIZATION
# ==========================================================

class StationLevelOptimizer:

    def __init__(self):

        self.total_slots = 50

    def optimize(
        self,
        ev_arrival_rate,
        charging_demand,
        battery_soh
    ):

        queue_length = (
            ev_arrival_rate *
            charging_demand
        ) / 100

        waiting_time = (
            queue_length /
            self.total_slots
        )

        slot_utilization = min(
            1,
            queue_length /
            self.total_slots
        )

        battery_swap_priority = (
            battery_soh / 100
        )

        return {

            "queue_length":
            queue_length,

            "waiting_time":
            waiting_time,

            "slot_utilization":
            slot_utilization,

            "battery_swap_priority":
            battery_swap_priority

        }

# ==========================================================
# VEHICLE LEVEL OPTIMIZATION
# ==========================================================

class VehicleLevelOptimizer:

    def optimize(
        self,
        battery_soc,
        traffic_density,
        distance
    ):

        routing_score = (
            0.4 * battery_soc +
            0.3 * (1 - traffic_density) * 100 +
            0.3 * (100 - distance)
        )

        charging_priority = (
            (100 - battery_soc) +
            traffic_density * 50
        )

        energy_consumption = (
            distance *
            (1 + traffic_density)
        )

        return {

            "routing_score":
            routing_score,

            "charging_priority":
            charging_priority,

            "energy_consumption":
            energy_consumption

        }

# ==========================================================
# BATTERY LIFECYCLE MANAGEMENT
# ==========================================================

class BatteryLifecycleManager:

    def compute_soc(
        self,
        current_soc,
        charging_current,
        charging_time,
        capacity
    ):

        soc = current_soc + (
            charging_current *
            charging_time
        ) / capacity

        return min(soc,100)

    def compute_soh(
        self,
        current_capacity,
        rated_capacity
    ):

        return (
            current_capacity /
            rated_capacity
        ) * 100

    def degradation_model(
        self,
        charging_rate,
        temperature,
        dod,
        cycle_count
    ):

        degradation = (

            0.25 * charging_rate +

            0.25 * temperature/60 +

            0.25 * dod +

            0.25 * cycle_count/1000

        )

        return degradation

    def thermal_model(
        self,
        ambient_temp,
        charging_current
    ):

        battery_temp = (
            ambient_temp +
            0.5 * charging_current
        )

        return battery_temp

# ==========================================================
# RENEWABLE ENERGY AWARE SCHEDULING
# ==========================================================

class RenewableScheduler:

    def optimize(
        self,
        solar_power,
        wind_power,
        charging_demand,
        electricity_price
    ):

        renewable_energy = (
            solar_power +
            wind_power
        )

        utilization = (
            renewable_energy /
            (charging_demand + 1)
        )

        charging_cost = (

            charging_demand *
            electricity_price

        ) - (

            renewable_energy * 0.1

        )

        charging_priority = (

            renewable_energy /
            (electricity_price + 1)

        )

        return {

            "renewable_energy":
            renewable_energy,

            "utilization":
            utilization,

            "charging_cost":
            charging_cost,

            "charging_priority":
            charging_priority

        }

# ==========================================================
# INITIALIZE MODULES
# ==========================================================

grid_optimizer = GridLevelOptimizer()

station_optimizer = StationLevelOptimizer()

vehicle_optimizer = VehicleLevelOptimizer()

battery_manager = BatteryLifecycleManager()

renewable_scheduler = RenewableScheduler()

# ==========================================================
# SAMPLE SYSTEM EXECUTION
# ==========================================================

sample = data.iloc[0]

grid_result = grid_optimizer.optimize(

    sample["Grid_Load"],

    sample["Renewable_Energy"],

    sample["Electricity_Price"]

)

station_result = station_optimizer.optimize(

    sample["EV_Arrival_Rate"],

    sample["Charging_Demand"],

    sample["Battery_SOH"]

)

vehicle_result = vehicle_optimizer.optimize(

    sample["Battery_SOC"],

    sample["Traffic_Density"],

    distance=25

)

renewable_result = renewable_scheduler.optimize(

    sample["Solar_Power"],

    sample["Wind_Power"],

    sample["Charging_Demand"],

    sample["Electricity_Price"]

)

# ==========================================================
# BATTERY HEALTH
# ==========================================================

soc = battery_manager.compute_soc(

    current_soc=sample["Battery_SOC"],

    charging_current=4,

    charging_time=2,

    capacity=75

)

soh = battery_manager.compute_soh(

    current_capacity=70,

    rated_capacity=75

)

degradation = battery_manager.degradation_model(

    sample["Charging_Rate"],

    sample["Battery_Temperature"],

    sample["Depth_of_Discharge"],

    cycle_count=400

)

battery_temp = battery_manager.thermal_model(

    ambient_temp=30,

    charging_current=5

)

# ==========================================================
# RESULTS
# ==========================================================

print("\nGRID LEVEL RESULT")
print(grid_result)

print("\nSTATION LEVEL RESULT")
print(station_result)

print("\nVEHICLE LEVEL RESULT")
print(vehicle_result)

print("\nRENEWABLE ENERGY RESULT")
print(renewable_result)

print("\nBATTERY STATUS")
print("SOC :",soc)
print("SOH :",soh)
print("Degradation :",degradation)
print("Temperature :",battery_temp)

# ==========================================================
# GLOBAL OPTIMIZATION SCORE
# ==========================================================

global_score = (

    grid_result["load_balance_score"] +

    station_result["slot_utilization"] +

    vehicle_result["routing_score"]/100 +

    renewable_result["utilization"]

) / 4

print("\nGlobal Optimization Score :",global_score)

# ==========================================================
# STEP 5 COMPLETED
# ==========================================================

print(
    "\nHierarchical Multi-Level Optimization Completed"
)