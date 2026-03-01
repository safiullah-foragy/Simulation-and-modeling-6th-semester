import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from collections import deque

class M_M_1_Queue:
    def __init__(self, mean_inter_arrival, mean_service, max_customers):
        """
        Initialize M/M/1 queue simulation
        
        Parameters:
        mean_inter_arrival: Mean inter-arrival time (1/λ)
        mean_service: Mean service time (1/μ)
        max_customers: Maximum number of customers to simulate
        """
        self.mean_inter_arrival = mean_inter_arrival
        self.mean_service = mean_service
        self.max_customers = max_customers
        self.arrival_rate = 1 / mean_inter_arrival
        self.service_rate = 1 / mean_service
        
    def generate_exponential(self, mean):
        """Generate exponential random variate"""
        return np.random.exponential(mean)
    
    def simulate(self):
        """Run the M/M/1 queue simulation"""
        # Initialize variables
        clock = 0.0
        server_busy = False
        queue = deque()
        
        # Statistics
        arrival_times = []
        service_start_times = []
        service_end_times = []
        queue_lengths = []
        time_in_queue = []
        server_busy_times = []
        
        # Generate first arrival
        next_arrival = self.generate_exponential(self.mean_inter_arrival)
        next_departure = float('inf')
        
        customer_count = 0
        
        while customer_count < self.max_customers:
            # Determine next event
            if next_arrival <= next_departure:
                # Arrival event
                clock = next_arrival
                customer_count += 1
                
                # Record arrival
                arrival_times.append(clock)
                queue_lengths.append((clock, len(queue)))
                
                # Update server busy time statistics
                if server_busy:
                    server_busy_times.append((clock, 1))
                else:
                    server_busy_times.append((clock, 0))
                
                # Generate next arrival
                next_arrival = clock + self.generate_exponential(self.mean_inter_arrival)
                
                if not server_busy:
                    # Server is idle, start service immediately
                    server_busy = True
                    service_start_times.append(clock)
                    service_end = clock + self.generate_exponential(self.mean_service)
                    service_end_times.append(service_end)
                    next_departure = service_end
                    time_in_queue.append(0)
                else:
                    # Server is busy, add to queue
                    queue.append((customer_count, clock))
                    
            else:
                # Departure event
                clock = next_departure
                queue_lengths.append((clock, len(queue)))
                
                server_busy_times.append((clock, 1 if server_busy else 0))
                
                if queue:
                    # Start serving next customer
                    customer_id, arrival_time = queue.popleft()
                    service_start_times.append(clock)
                    time_in_queue.append(clock - arrival_time)
                    service_end = clock + self.generate_exponential(self.mean_service)
                    service_end_times.append(service_end)
                    next_departure = service_end
                else:
                    # No customers in queue
                    server_busy = False
                    next_departure = float('inf')
        
        # Calculate statistics
        avg_delay_in_queue = np.mean(time_in_queue)
        
        # Average number in queue (time-averaged)
        total_time = clock
        area_under_queue = 0
        prev_time = 0
        prev_queue_length = 0
        
        for time, length in queue_lengths:
            area_under_queue += prev_queue_length * (time - prev_time)
            prev_time = time
            prev_queue_length = length
        
        avg_number_in_queue = area_under_queue / total_time
        
        # Server utilization (time-averaged): sum durations when server was busy
        total_busy_time = 0.0
        for i in range(len(queue_lengths) - 1):
            t_i, _ = queue_lengths[i]
            t_next, _ = queue_lengths[i + 1]
            interval = t_next - t_i
            # server_busy_times aligns with queue_lengths by event index
            if i < len(server_busy_times) and server_busy_times[i][1] == 1:
                total_busy_time += interval

        server_utilization = total_busy_time / total_time if total_time > 0 else 0.0
        
        return {
            'Average delay in queue': avg_delay_in_queue,
            'Average number in queue': avg_number_in_queue,
            'Server utilization': server_utilization,
            'Time simulation ended': total_time,
            'Queue lengths': [length for _, length in queue_lengths],
            'Queue times': time_in_queue
        }

# Run simulation
np.random.seed(42)  # For reproducibility
sim = M_M_1_Queue(mean_inter_arrival=1.0, mean_service=0.5, max_customers=1000)
results = sim.simulate()

print("M/M/1 Queue Simulation Results")
print("=" * 40)
for key, value in results.items():
    if key not in ['Queue lengths', 'Queue times']:
        print(f"{key}: {value:.4f}")

# Plotting
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Queue length over time
axes[0, 0].plot(results['Queue lengths'][:200])
axes[0, 0].set_title('Queue Length Over Time')
axes[0, 0].set_xlabel('Event Number')
axes[0, 0].set_ylabel('Queue Length')
axes[0, 0].grid(True)

# Histogram of waiting times
axes[0, 1].hist(results['Queue times'], bins=30, edgecolor='black', alpha=0.7)
axes[0, 1].set_title('Distribution of Waiting Times')
axes[0, 1].set_xlabel('Waiting Time')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].grid(True)

# Theoretical vs simulated mean waiting time
theoretical_mean = (sim.mean_service) / (1 - sim.arrival_rate * sim.mean_service)
axes[1, 0].bar(['Theoretical', 'Simulated'], 
               [theoretical_mean, results['Average delay in queue']],
               color=['blue', 'orange'])
axes[1, 0].set_title('Mean Waiting Time Comparison')
axes[1, 0].set_ylabel('Mean Waiting Time')
axes[1, 0].grid(True, axis='y')

# Server utilization
axes[1, 1].bar(['Utilization'], [results['Server utilization']], color='green')
axes[1, 1].set_title('Server Utilization')
axes[1, 1].set_ylabel('Utilization')
axes[1, 1].set_ylim([0, 1])
axes[1, 1].grid(True, axis='y')

plt.tight_layout()
plt.show()