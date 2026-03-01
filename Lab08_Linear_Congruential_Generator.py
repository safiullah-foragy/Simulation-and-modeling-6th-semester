import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import pandas as pd

class LinearCongruentialGenerator:
    def __init__(self, seed=1, a=1664525, c=1013904223, m=2**32):
        """
        Initialize LCG with parameters
        
        Common parameters:
        - glibc: a=1103515245, c=12345, m=2^31
        - Numerical Recipes: a=1664525, c=1013904223, m=2^32
        - Borland C/C++: a=22695477, c=1, m=2^32
        """
        self.seed = seed
        self.current = seed
        self.a = a
        self.c = c
        self.m = m
        self.sequence = [seed]
        
    def next(self):
        """Generate next random number"""
        self.current = (self.a * self.current + self.c) % self.m
        self.sequence.append(self.current)
        return self.current
    
    def generate_uniform(self, n=1000):
        """Generate n uniform(0,1) random numbers"""
        uniforms = []
        for _ in range(n):
            self.next()
            uniforms.append(self.current / self.m)
        return np.array(uniforms)
    
    def generate_range(self, n=1000, low=0, high=1):
        """Generate n random numbers in [low, high]"""
        uniforms = self.generate_uniform(n)
        return low + (high - low) * uniforms
    
    def reset(self, seed=None):
        """Reset generator to initial state"""
        if seed is not None:
            self.seed = seed
        self.current = self.seed
        self.sequence = [self.seed]
    
    def analyze_sequence(self, n=10000):
        """Analyze statistical properties of generated sequence"""
        self.reset()
        numbers = self.generate_uniform(n)
        
        # Statistical tests
        mean = np.mean(numbers)
        variance = np.var(numbers)
        theoretical_mean = 0.5
        theoretical_variance = 1/12
        
        # Autocorrelation test
        autocorr = np.correlate(numbers - mean, numbers - mean, mode='full')
        autocorr = autocorr[autocorr.size // 2:] / autocorr[autocorr.size // 2]
        
        # Chi-square test for uniformity
        hist, bin_edges = np.histogram(numbers, bins=20)
        expected = n / 20
        chi_square = np.sum((hist - expected)**2 / expected)
        chi_p_value = 1 - stats.chi2.cdf(chi_square, 19)
        
        # Runs test for randomness
        runs = 1
        for i in range(1, len(numbers)):
            if numbers[i] > numbers[i-1]:
                runs += 1
        
        expected_runs = (2*n - 1)/3
        runs_std = np.sqrt((16*n - 29)/90)
        runs_z = (runs - expected_runs) / runs_std
        
        results = {
            'Sample Mean': mean,
            'Theoretical Mean': theoretical_mean,
            'Sample Variance': variance,
            'Theoretical Variance': theoretical_variance,
            'Chi-Square Statistic': chi_square,
            'Chi-Square p-value': chi_p_value,
            'Runs Test Z-score': runs_z,
            'Period': self.find_period()
        }
        
        return results, numbers
    
    def find_period(self, max_period=100000):
        """Find the period of the generator"""
        self.reset()
        seen = {}
        
        for i in range(max_period):
            val = self.next()
            if val in seen:
                return i - seen[val]
            seen[val] = i
        
        return max_period
    
    def plot_analysis(self, n=10000):
        """Generate comprehensive plots for analysis"""
        results, numbers = self.analyze_sequence(n)
        
        fig = plt.figure(figsize=(16, 12))
        
        # 1. Histogram
        ax1 = plt.subplot(3, 3, 1)
        ax1.hist(numbers, bins=50, density=True, alpha=0.7, 
                color='skyblue', edgecolor='black')
        ax1.axhline(y=1, color='red', linestyle='--', label='Uniform PDF')
        ax1.set_title('Histogram of Generated Numbers')
        ax1.set_xlabel('Value')
        ax1.set_ylabel('Density')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Sequence plot
        ax2 = plt.subplot(3, 3, 2)
        ax2.plot(numbers[:500], 'b-', alpha=0.7, linewidth=0.5)
        ax2.set_title('First 500 Generated Numbers')
        ax2.set_xlabel('Index')
        ax2.set_ylabel('Value')
        ax2.grid(True, alpha=0.3)
        
        # 3. Scatter plot of consecutive pairs
        ax3 = plt.subplot(3, 3, 3)
        ax3.scatter(numbers[:-1], numbers[1:], s=1, alpha=0.5, c='blue')
        ax3.set_title('Consecutive Pairs Scatter Plot')
        ax3.set_xlabel('X[i]')
        ax3.set_ylabel('X[i+1]')
        ax3.set_aspect('equal')
        ax3.grid(True, alpha=0.3)
        
        # 4. Autocorrelation
        ax4 = plt.subplot(3, 3, 4)
        autocorr = [1] + [np.corrcoef(numbers[:-i], numbers[i:])[0, 1] 
                          for i in range(1, 50)]
        ax4.bar(range(len(autocorr)), autocorr, alpha=0.7, color='green')
        ax4.axhline(y=0, color='red', linestyle='-', linewidth=0.5)
        ax4.axhline(y=1.96/np.sqrt(n), color='red', linestyle='--', 
                   label='95% CI')
        ax4.axhline(y=-1.96/np.sqrt(n), color='red', linestyle='--')
        ax4.set_title('Autocorrelation Function')
        ax4.set_xlabel('Lag')
        ax4.set_ylabel('Correlation')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 5. QQ plot
        ax5 = plt.subplot(3, 3, 5)
        stats.probplot(numbers, dist="uniform", plot=ax5)
        ax5.set_title('Q-Q Plot (Uniform)')
        ax5.grid(True, alpha=0.3)
        
        # 6. Running mean
        ax6 = plt.subplot(3, 3, 6)
        running_mean = np.cumsum(numbers) / (np.arange(len(numbers)) + 1)
        ax6.plot(running_mean, 'b-', linewidth=1)
        ax6.axhline(y=0.5, color='red', linestyle='--', label='Theoretical Mean')
        ax6.set_title('Running Mean')
        ax6.set_xlabel('Number of Samples')
        ax6.set_ylabel('Cumulative Mean')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        
        # 7. 3D plot of triplets
        ax7 = plt.subplot(3, 3, 7, projection='3d')
        n_trip = (len(numbers) // 3) * 3  # trim to multiple of 3
        ax7.scatter(numbers[:n_trip:3], numbers[1:n_trip:3], numbers[2:n_trip:3], 
                   s=1, alpha=0.5, c='purple')
        ax7.set_title('3D Scatter Plot of Triplets')
        ax7.set_xlabel('X[i]')
        ax7.set_ylabel('X[i+1]')
        ax7.set_zlabel('X[i+2]')
        
        # 8. Spectral test visualization
        ax8 = plt.subplot(3, 3, 8)
        # Create 2D lattice points
        points = np.column_stack((numbers[:-1], numbers[1:]))
        ax8.hexbin(points[:, 0], points[:, 1], gridsize=50, cmap='YlOrRd')
        ax8.set_title('2D Density Plot (Spectral Test)')
        ax8.set_xlabel('X[i]')
        ax8.set_ylabel('X[i+1]')
        plt.colorbar(ax8.hexbin(points[:, 0], points[:, 1], gridsize=50), 
                    ax=ax8, label='Count')
        
        # 9. Statistics table
        ax9 = plt.subplot(3, 3, 9)
        stats_text = f"""LCG Parameters:
        a = {self.a}
        c = {self.c}
        m = {self.m}
        seed = {self.seed}
        
        Statistics:
        Mean: {results['Sample Mean']:.4f}
        Variance: {results['Sample Variance']:.6f}
        Chi-sq p-val: {results['Chi-Square p-value']:.4f}
        Runs Z-score: {results['Runs Test Z-score']:.4f}
        Period: {results['Period']}"""
        
        ax9.text(0.1, 0.5, stats_text, transform=ax9.transAxes,
                fontsize=10, verticalalignment='center',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        ax9.axis('off')
        
        plt.suptitle('Linear Congruential Generator Analysis', fontsize=16, y=1.02)
        plt.tight_layout()
        plt.show()
        
        return results

# Demonstrate LCG
print("Linear Congruential Generator (LCG)")
print("=" * 40)

# Test different parameter sets
param_sets = [
    {"name": "Numerical Recipes", "a": 1664525, "c": 1013904223, "m": 2**32},
    {"name": "glibc", "a": 1103515245, "c": 12345, "m": 2**31},
    {"name": "Borland", "a": 22695477, "c": 1, "m": 2**32},
    {"name": "Minimal Standard", "a": 16807, "c": 0, "m": 2**31 - 1}
]

for params in param_sets:
    print(f"\nTesting: {params['name']}")
    print("-" * 30)
    
    lcg = LinearCongruentialGenerator(
        seed=1, 
        a=params['a'], 
        c=params['c'], 
        m=params['m']
    )
    
    results = lcg.plot_analysis(n=10000)
    
    for key, value in results.items():
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

# Compare different seeds
print("\n\nEffect of Different Seeds")
print("=" * 40)

seeds = [1, 42, 123, 999]
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for idx, seed in enumerate(seeds):
    ax = axes[idx // 2, idx % 2]
    
    lcg = LinearCongruentialGenerator(seed=seed)
    numbers = lcg.generate_uniform(1000)
    
    ax.hist(numbers, bins=30, density=True, alpha=0.7,
            color='skyblue', edgecolor='black')
    ax.axhline(y=1, color='red', linestyle='--')
    ax.set_title(f'Seed = {seed}')
    ax.set_xlabel('Value')
    ax.set_ylabel('Density')
    ax.grid(True, alpha=0.3)

plt.suptitle('LCG with Different Seeds', fontsize=14)
plt.tight_layout()
plt.show()