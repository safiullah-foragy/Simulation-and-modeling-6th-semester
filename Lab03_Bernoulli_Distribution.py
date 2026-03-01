import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

class BernoulliDistribution:
    def __init__(self, p, size=1000):
        """
        Bernoulli distribution simulation
        
        Parameters:
        p: probability of success (0 ≤ p ≤ 1)
        size: number of trials
        """
        self.p = p
        self.size = size
        self.samples = None
        
    def generate_samples(self):
        """Generate Bernoulli random variates"""
        # Method 1: Using uniform random numbers
        u = np.random.uniform(0, 1, self.size)
        self.samples = (u < self.p).astype(int)
        
        return self.samples
    
    def calculate_statistics(self):
        """Calculate sample statistics"""
        if self.samples is None:
            self.generate_samples()
            
        mean = np.mean(self.samples)
        variance = np.var(self.samples)
        
        # Theoretical values
        theo_mean = self.p
        theo_variance = self.p * (1 - self.p)
        
        return {
            'Sample Mean': mean,
            'Theoretical Mean': theo_mean,
            'Sample Variance': variance,
            'Theoretical Variance': theo_variance,
            'Number of Successes': np.sum(self.samples),
            'Number of Failures': self.size - np.sum(self.samples)
        }
    
    def plot_distribution(self):
        """Plot the Bernoulli distribution"""
        if self.samples is None:
            self.generate_samples()
            
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Bar plot of empirical distribution
        values, counts = np.unique(self.samples, return_counts=True)
        axes[0].bar(['Failure (0)', 'Success (1)'], counts, 
                   color=['red', 'green'], alpha=0.7, edgecolor='black')
        axes[0].set_title(f'Bernoulli Distribution (p={self.p})')
        axes[0].set_xlabel('Outcome')
        axes[0].set_ylabel('Frequency')
        
        # Add theoretical probabilities as horizontal lines
        axes[0].axhline(y=self.size * (1-self.p), color='red', linestyle='--', 
                       label=f'Theoretical Failures: {self.size*(1-self.p):.0f}')
        axes[0].axhline(y=self.size * self.p, color='green', linestyle='--', 
                       label=f'Theoretical Successes: {self.size*self.p:.0f}')
        axes[0].legend()
        
        # Scatter plot of samples
        axes[1].scatter(range(len(self.samples[:100])), self.samples[:100], 
                       alpha=0.6, s=30, c=self.samples[:100], cmap='RdYlGn')
        axes[1].set_title('First 100 Samples')
        axes[1].set_xlabel('Sample Index')
        axes[1].set_ylabel('Outcome')
        axes[1].set_yticks([0, 1])
        axes[1].grid(True, alpha=0.3)
        
        # Comparison of different p values
        p_values = [0.1, 0.3, 0.5, 0.7, 0.9]
        means = []
        variances = []
        
        for p in p_values:
            samples = (np.random.uniform(0, 1, self.size) < p).astype(int)
            means.append(np.mean(samples))
            variances.append(np.var(samples))
        
        axes[2].plot(p_values, means, 'bo-', label='Sample Mean', linewidth=2)
        axes[2].plot(p_values, p_values, 'r--', label='Theoretical Mean', linewidth=2)
        axes[2].set_title('Mean vs p')
        axes[2].set_xlabel('p')
        axes[2].set_ylabel('Mean')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

# Demonstrate Bernoulli distribution
np.random.seed(42)

print("Bernoulli Distribution Simulation")
print("=" * 40)

# Test with different p values
for p in [0.3, 0.5, 0.7]:
    print(f"\nTesting with p = {p}")
    bern = BernoulliDistribution(p, size=1000)
    stats_dict = bern.calculate_statistics()
    
    for key, value in stats_dict.items():
        print(f"{key}: {value:.4f}")
    
    bern.plot_distribution()