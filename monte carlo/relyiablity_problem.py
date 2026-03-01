import random
import matplotlib.pyplot as plt
import numpy as np

class ReliabilityProblem:
    """
    A manufacturing plant with three bearings.
    Compares two repair strategies over a 30,000-hour period:
      - Single Repair: replace only failed bearing(s)
      - All Repair   : replace all three whenever any one fails
    """
    def __init__(self, simulations=1000):
        self.simulations = simulations
        self.bearing_life_probabilities = {
            1000: 0.10,
            1100: 0.14,
            1200: 0.24,
            1300: 0.14,
            1400: 0.12,
            1500: 0.10,
            1600: 0.06,
            1700: 0.05,
            1800: 0.03,
            1900: 0.02,
        }
        self.delay_times_probabilities = {
            4: 0.30,
            6: 0.60,
            8: 0.10,
        }

    def sample_from_distribution(self, distribution):
        rand_value = random.random()
        cumulative_probability = 0.0
        for value, probability in distribution.items():
            cumulative_probability += probability
            if rand_value <= cumulative_probability:
                return value
        return value  # fallback

    def run_single_repair(self, time_limit=30000):
        clock_1 = clock_2 = clock_3 = 0
        total_cost = 0
        bearing_cost = 0
        downtime_cost_total = 0
        repairman_cost_total = 0

        for _ in range(self.simulations):
            life_1 = self.sample_from_distribution(self.bearing_life_probabilities)
            delay_1 = self.sample_from_distribution(self.delay_times_probabilities)
            clock_1 += life_1

            life_2 = self.sample_from_distribution(self.bearing_life_probabilities)
            delay_2 = self.sample_from_distribution(self.delay_times_probabilities)
            clock_2 += life_2

            life_3 = self.sample_from_distribution(self.bearing_life_probabilities)
            delay_3 = self.sample_from_distribution(self.delay_times_probabilities)
            clock_3 += life_3

            cost_of_bearings = 3 * 20
            bearing_cost += cost_of_bearings
            total_delay = delay_1 + delay_2 + delay_3

            if clock_1 == clock_2 == clock_3:
                repair_delay = 40
            elif clock_1 == clock_2 or clock_2 == clock_3 or clock_1 == clock_3:
                repair_delay = 50
            else:
                repair_delay = 60

            downtime_cost = (total_delay + repair_delay) * 5
            downtime_cost_total += downtime_cost
            
            repairman_cost = repair_delay * 25 / 60
            repairman_cost_total += repairman_cost
            
            total_cost += cost_of_bearings + downtime_cost + repairman_cost

            if min(clock_1, clock_2, clock_3) >= time_limit:
                break

        return total_cost, bearing_cost, downtime_cost_total, repairman_cost_total

    def run_all_repair(self, time_limit=30000):
        clock = 0
        total_delay = 0
        count = 0

        for _ in range(self.simulations):
            count += 1
            life_1 = self.sample_from_distribution(self.bearing_life_probabilities)
            life_2 = self.sample_from_distribution(self.bearing_life_probabilities)
            life_3 = self.sample_from_distribution(self.bearing_life_probabilities)
            clock += min(life_1, life_2, life_3)

            delay = self.sample_from_distribution(self.delay_times_probabilities)
            total_delay += delay

            if clock >= time_limit:
                break

        cost_of_bearings = 3 * count * 20
        downtime_cost = (total_delay + count * 40) * 5
        repairman_cost = (count * 40) * 25 / 60
        total_cost = cost_of_bearings + downtime_cost + repairman_cost
        return total_cost, cost_of_bearings, downtime_cost, repairman_cost
    
    def plot_bearing_life_distribution(self):
        """Plot the bearing life probability distribution"""
        lives = list(self.bearing_life_probabilities.keys())
        probs = list(self.bearing_life_probabilities.values())
        
        plt.figure(figsize=(10, 5))
        plt.bar(lives, probs, width=80, alpha=0.7, color='steelblue', edgecolor='black')
        plt.xlabel('Bearing Life (hours)', fontsize=12)
        plt.ylabel('Probability', fontsize=12)
        plt.title('Bearing Life Probability Distribution', fontsize=14, fontweight='bold')
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
    
    def plot_comparison(self, single_costs, all_costs):
        """
        Plot comprehensive comparison between single and all repair strategies
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. Total Cost Comparison
        strategies = ['Single Repair', 'All Repair']
        total_costs = [single_costs[0], all_costs[0]]
        colors = ['#ff6b6b' if single_costs[0] > all_costs[0] else '#51cf66',
                  '#51cf66' if all_costs[0] < single_costs[0] else '#ff6b6b']
        
        axes[0, 0].bar(strategies, total_costs, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
        axes[0, 0].set_ylabel('Total Cost ($)', fontsize=12)
        axes[0, 0].set_title('Total Cost Comparison', fontsize=13, fontweight='bold')
        axes[0, 0].grid(axis='y', alpha=0.3)
        for i, v in enumerate(total_costs):
            axes[0, 0].text(i, v + max(total_costs)*0.02, f'${v:,.2f}', 
                           ha='center', va='bottom', fontweight='bold')
        
        # 2. Cost Breakdown - Single Repair
        single_labels = ['Bearings', 'Downtime', 'Repairman']
        single_values = [single_costs[1], single_costs[2], single_costs[3]]
        colors_single = ['#ffd43b', '#ff6b6b', '#74c0fc']
        
        axes[0, 1].pie(single_values, labels=single_labels, autopct='%1.1f%%', 
                       colors=colors_single, startangle=90, textprops={'fontsize': 10})
        axes[0, 1].set_title('Single Repair: Cost Breakdown', fontsize=13, fontweight='bold')
        
        # 3. Cost Breakdown - All Repair
        all_labels = ['Bearings', 'Downtime', 'Repairman']
        all_values = [all_costs[1], all_costs[2], all_costs[3]]
        colors_all = ['#ffd43b', '#ff6b6b', '#74c0fc']
        
        axes[1, 0].pie(all_values, labels=all_labels, autopct='%1.1f%%', 
                       colors=colors_all, startangle=90, textprops={'fontsize': 10})
        axes[1, 0].set_title('All Repair: Cost Breakdown', fontsize=13, fontweight='bold')
        
        # 4. Component Cost Comparison
        components = ['Bearings', 'Downtime', 'Repairman']
        x_pos = np.arange(len(components))
        width = 0.35
        
        axes[1, 1].bar(x_pos - width/2, single_values, width, label='Single Repair', 
                       color='#ff8787', alpha=0.8, edgecolor='black')
        axes[1, 1].bar(x_pos + width/2, all_values, width, label='All Repair', 
                       color='#5fd4a0', alpha=0.8, edgecolor='black')
        
        axes[1, 1].set_xlabel('Cost Component', fontsize=12)
        axes[1, 1].set_ylabel('Cost ($)', fontsize=12)
        axes[1, 1].set_title('Cost Components Comparison', fontsize=13, fontweight='bold')
        axes[1, 1].set_xticks(x_pos)
        axes[1, 1].set_xticklabels(components)
        axes[1, 1].legend()
        axes[1, 1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    problem = ReliabilityProblem(simulations=300000)

    # Run simulations
    single_costs = problem.run_single_repair(30000)
    all_costs = problem.run_all_repair(30000)
    
    # Print results
    print("=" * 60)
    print("BEARING RELIABILITY SIMULATION RESULTS")
    print("=" * 60)
    print(f"\nSingle Repair Strategy:")
    print(f"  Total Cost         : ${single_costs[0]:,.2f}")
    print(f"  - Bearings Cost    : ${single_costs[1]:,.2f}")
    print(f"  - Downtime Cost    : ${single_costs[2]:,.2f}")
    print(f"  - Repairman Cost   : ${single_costs[3]:,.2f}")
    
    print(f"\nAll Repair Strategy:")
    print(f"  Total Cost         : ${all_costs[0]:,.2f}")
    print(f"  - Bearings Cost    : ${all_costs[1]:,.2f}")
    print(f"  - Downtime Cost    : ${all_costs[2]:,.2f}")
    print(f"  - Repairman Cost   : ${all_costs[3]:,.2f}")

    winner = "Single Repair" if single_costs[0] < all_costs[0] else "All Repair"
    savings = abs(single_costs[0] - all_costs[0])
    print(f"\n{'=' * 60}")
    print(f"Better strategy: {winner}")
    print(f"Cost savings   : ${savings:,.2f}")
    print(f"{'=' * 60}")
    
    print("\nGenerating visualizations...")
    
    # Plot bearing life distribution
    problem.plot_bearing_life_distribution()
    
    # Plot comprehensive comparison
    problem.plot_comparison(single_costs, all_costs)
