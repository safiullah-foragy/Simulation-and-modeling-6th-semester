import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import List, Tuple

@dataclass
class InventoryPolicy:
    """Inventory policy parameters"""
    review_period: int
    order_up_to_level: int
    reorder_point: int
    order_quantity: int

class InventorySimulation:
    def __init__(self, 
                 initial_inventory: int,
                 holding_cost: float,
                 shortage_cost: float,
                 ordering_cost: float,
                 lead_time_mean: float,
                 demand_mean: float,
                 simulation_days: int):
        
        self.inventory = initial_inventory
        self.holding_cost = holding_cost
        self.shortage_cost = shortage_cost
        self.ordering_cost = ordering_cost
        self.lead_time_mean = lead_time_mean
        self.demand_mean = demand_mean
        self.simulation_days = simulation_days
        
        # Tracking variables
        self.inventory_history = []
        self.costs_history = []
        self.orders_placed = []
        
    def generate_lead_time(self):
        """Generate random lead time (exponential)"""
        return np.random.exponential(self.lead_time_mean)
    
    def generate_demand(self):
        """Generate random demand (Poisson)"""
        return np.random.poisson(self.demand_mean)
    
    def simulate_fixed_order_quantity(self, reorder_point: int, order_quantity: int):
        """Simulate fixed order quantity system"""
        self.inventory = 100  # Reset inventory
        outstanding_orders = []  # List of (arrival_day, quantity)
        
        for day in range(self.simulation_days):
            # Check for arriving orders
            arrived_orders = [order for order in outstanding_orders if order[0] == day]
            for order in arrived_orders:
                self.inventory += order[1]
                outstanding_orders.remove(order)
            
            # Generate demand
            demand = self.generate_demand()
            
            # Satisfy demand
            if self.inventory >= demand:
                self.inventory -= demand
                shortage = 0
            else:
                shortage = demand - self.inventory
                self.inventory = 0
            
            # Check if need to order
            if self.inventory <= reorder_point and not outstanding_orders:
                lead_time = self.generate_lead_time()
                arrival_day = day + lead_time
                outstanding_orders.append((arrival_day, order_quantity))
                self.orders_placed.append((day, order_quantity))
            
            # Calculate costs
            holding = self.inventory * self.holding_cost
            shortage_cost = shortage * self.shortage_cost
            ordering = self.ordering_cost if len(self.orders_placed) > 0 else 0
            
            self.inventory_history.append((day, self.inventory))
            self.costs_history.append(holding + shortage_cost + ordering)
    
    def simulate_periodic_review(self, review_period: int, order_up_to_level: int):
        """Simulate periodic review system"""
        self.inventory = 100  # Reset inventory
        outstanding_orders = []
        
        for day in range(self.simulation_days):
            # Check for arriving orders
            arrived_orders = [order for order in outstanding_orders if order[0] == day]
            for order in arrived_orders:
                self.inventory += order[1]
                outstanding_orders.remove(order)
            
            # Generate demand
            demand = self.generate_demand()
            
            # Satisfy demand
            if self.inventory >= demand:
                self.inventory -= demand
            else:
                self.inventory = 0
            
            # Review inventory at specified intervals
            if day % review_period == 0:
                order_quantity = max(0, order_up_to_level - self.inventory)
                if order_quantity > 0:
                    lead_time = self.generate_lead_time()
                    arrival_day = day + lead_time
                    outstanding_orders.append((arrival_day, order_quantity))
                    self.orders_placed.append((day, order_quantity))
            
            self.inventory_history.append((day, self.inventory))

# Run simulation
np.random.seed(42)
sim = InventorySimulation(
    initial_inventory=100,
    holding_cost=1.0,
    shortage_cost=10.0,
    ordering_cost=50.0,
    lead_time_mean=3,
    demand_mean=20,
    simulation_days=100
)

# Compare different policies
policies = [
    {"name": "Fixed Order Q=50, ROP=30", "type": "fixed", "rop": 30, "q": 50},
    {"name": "Fixed Order Q=100, ROP=50", "type": "fixed", "rop": 50, "q": 100},
    {"name": "Periodic Review, Period=7, OUT=150", "type": "periodic", "period": 7, "out": 150},
    {"name": "Periodic Review, Period=14, OUT=250", "type": "periodic", "period": 14, "out": 250},
]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for idx, policy in enumerate(policies):
    sim.inventory_history = []
    if policy["type"] == "fixed":
        sim.simulate_fixed_order_quantity(policy["rop"], policy["q"])
    else:
        sim.simulate_periodic_review(policy["period"], policy["out"])
    
    days, inventory = zip(*sim.inventory_history)
    ax = axes[idx // 2, idx % 2]
    ax.plot(days, inventory, linewidth=1)
    ax.set_title(policy["name"])
    ax.set_xlabel("Day")
    ax.set_ylabel("Inventory Level")
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='r', linestyle='--', alpha=0.5, label='Stockout')
    ax.legend()

plt.tight_layout()
plt.show()